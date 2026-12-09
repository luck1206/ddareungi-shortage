import argparse
import csv
import json
import sqlite3
import subprocess
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date, timedelta
from itertools import groupby, islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


START = date(2023, 1, 1)
END = date(2025, 12, 31)
YEARS = (2023, 2024, 2025)
KEY = ("station_id", "date")
LABELS = ("shortage_07_09", "shortage_transition_07_09",
          "shortage", "shortage_transition_07_10")
TARGET = KEY + ("stock_07", "min_stock", "shortage", "stock_08", "stock_09",
                "stock_10", "min_stock_07_09") + tuple(x for x in LABELS if x != "shortage")
FEATURES = ("rentals_lag_1", "rentals_lag_7", "shortage_lag_7", "stock_17_lag_1")
HISTORY = KEY + FEATURES + tuple(x + "_status" for x in FEATURES)
META = ("station_name", "capacity", "latitude", "longitude", "district", "snapshot")
MERGED = TARGET + HISTORY[2:] + META + ("metadata_available_date",)
STATION = ("station_id",) + META
FIELDS = {
    "station_id": "대여소 번호. 연결 키",
    "date": "서울 현지 예측 대상일. 연결 키",
    "stock_07": "07시대 실제 관측 최솟값. 학습 입력 제외",
    "stock_08": "08시대 실제 관측 최솟값. 학습 입력 제외",
    "stock_09": "09시대 실제 관측 최솟값. 학습 입력 제외",
    "stock_10": "10시대 실제 관측 최솟값. 학습 입력 제외",
    "min_stock": "07·08·09·10시대 최솟값. 4시간 완전 관측 필요. 학습 입력 제외",
    "min_stock_07_09": "07·08·09시대 최솟값. 3시간 완전 관측 필요. 학습 입력 제외",
    "shortage": "기본 정답. 07·08·09·10시대 중 2대 이하",
    "shortage_07_09": "비교 정답. 07·08·09시대 중 2대 이하",
    "shortage_transition_07_09": "비교 정답. 07시대 최저 3대 이상, 08·09시대 중 2대 이하",
    "shortage_transition_07_10": "비교 정답. 07시대 최저 3대 이상, 08·09·10시대 중 2대 이하",
    "rentals_lag_1": "전날 하루 대여량. 대여 원본 미확보 시 결측",
    "rentals_lag_7": "7일 전 하루 대여량. 대여 원본 미확보 시 결측",
    "shortage_lag_7": "정확히 7일 전의 기본 부족 라벨",
    "stock_17_lag_1": "정확히 전날의 17시대 실제 관측 최솟값",
    "station_name": "스냅샷 대여소 이름",
    "capacity": "스냅샷 시설 거치대 수",
    "latitude": "스냅샷 위도, WGS84",
    "longitude": "스냅샷 경도, WGS84",
    "district": "스냅샷 자치구",
    "snapshot": "선택한 반기 스냅샷 기준일",
    "metadata_available_date": "스냅샷 공개 가능일. 예측일 전날 이전 자료만 사용",
}
for feature in FEATURES:
    FIELDS[feature + "_status"] = "ok 관측 / outside_period 기간 밖 / unavailable_source 원본 미확보 / missing_observation 관측 누락"

METRICS = (
    ("전체 부족 비율", "부족 대여소·일 / 완전 관측 대여소·일"),
    ("부족률 80% 이상 대여소 비율", "개별 부족률 80% 이상 대여소 / 완전 관측 대여소"),
    ("부족 중 07시대 2대 이하 비율", "부족이면서 07시대 2대 이하인 건 / 전체 부족 건"),
    ("부족 건수 상위 10% 비중", "부족 건수 상위 10% 대여소의 부족 건 / 전체 부족 건"),
)


def schemas(fields):
    types = {"date": pa.date32(), "snapshot": pa.date32(),
             "metadata_available_date": pa.date32(), "latitude": pa.float64(),
             "longitude": pa.float64()}
    for field in ("station_name", "district", *(x + "_status" for x in FEATURES)):
        types[field] = pa.string()
    return pa.schema([(field, types.get(field, pa.int32())) for field in fields])


def status(day, value, source=True):
    if day < START:
        return "outside_period"
    if not source:
        return "unavailable_source"
    return "missing_observation" if value is None else "ok"


def make_label(stock, hours):
    values = [stock.get(hour) for hour in hours]
    if None in values:
        return None, None, None
    minimum = min(values)
    return minimum, int(minimum <= 2), int(values[0] >= 3 and min(values[1:]) <= 2)


def load_metadata(db):
    by_id = defaultdict(dict)
    checks = Counter()
    changes = []
    for sid, snap, name, location, lat, lon, cap in db.execute(
        "SELECT station_id,snapshot,station_name,district,latitude,longitude,rack_count "
        "FROM station WHERE substr(snapshot,1,4) BETWEEN '2023' AND '2025' ORDER BY 1,2"
    ):
        snap = date.fromisoformat(snap)
        if snap in by_id[sid]:
            raise ValueError(f"중복 대여소 스냅샷 {sid} {snap}")
        if (lat is not None or lon is not None) and not (
            lat is not None and lon is not None and 37.40 <= lat <= 37.75 and 126.70 <= lon <= 127.25
        ):
            checks["좌표 누락 또는 서울 범위 밖"] += 1
            lat = lon = None
        if cap is not None and cap <= 0:
            checks["유효하지 않은 거치대 수"] += 1
            cap = None
        record = (name or None, cap, lat, lon, location or None, snap)
        if by_id[sid]:
            previous = next(reversed(by_id[sid].values()))
            for col, old, new in zip(META[:5], previous, record):
                if old != new:
                    changes.append([sid, previous[5], snap, col, old, new])
        by_id[sid][snap] = record
        checks["스냅샷 행"] += 1
        checks["스냅샷 중복 키"] += 0
        for key, value in zip(META, record):
            checks[key + " 결측"] += value is None
    calendar = {}
    for day, snap, available in db.execute("SELECT date,snapshot,metadata_available_date FROM calendar"):
        if snap is not None and available is not None:
            day, snap, available = map(date.fromisoformat, (day, snap, available))
            if not snap <= available < day:
                raise ValueError("대여소 메타데이터 공개일 검증 실패")
            calendar[day] = (snap, available)
    return by_id, calendar, checks, changes


def load_rentals(path, db):
    by_station = defaultdict(dict)
    if path is None:
        # The existing V6 archive stores the original daily sums as calendar lags.
        # Recover the source date and require both lag columns to agree when they overlap.
        for sid, stamp, lag1, lag7 in db.execute(
            "SELECT station_id,date,rent_lag1,rent_lag7 FROM archive_v6_morning ORDER BY 1,2"
        ):
            day = date.fromisoformat(stamp)
            for lag, count in ((1, lag1), (7, lag7)):
                source_day = day - timedelta(days=lag)
                if count is not None and START <= source_day <= END:
                    if int(count) != count or count < 0:
                        raise ValueError("유효하지 않은 V6 대여량")
                    previous = by_station[sid].setdefault(source_day, int(count))
                    if previous != count:
                        raise ValueError(f"V6 대여량 날짜 복원 값 충돌 {sid} {source_day}")
        return by_station
    with ExitStack() as stack:
        fields = ("station_id", "date", "rent_count")
        if path.suffix.lower() == ".parquet":
            rows = (row for batch in pq.ParquetFile(path).iter_batches(columns=list(fields))
                    for row in zip(*(col.to_pylist() for col in batch.columns)))
        else:
            handle = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))
            rows = (tuple(row[field] for field in fields) for row in csv.DictReader(handle))
        for sid, day, count in rows:
            sid = int(sid)
            day = date.fromisoformat(str(day)[:10])
            if not START <= day <= END:
                continue
            if sid <= 0 or day in by_station[sid]:
                raise ValueError(f"하루 대여량 키 오류 {sid} {day}")
            if count is not None and count != "":
                integer = int(count)
                if integer < 0 or (not isinstance(count, str) and integer != count):
                    raise ValueError("유효하지 않은 하루 대여량")
                by_station[sid][day] = integer
            else:
                by_station[sid][day] = None
    return by_station


def audit_rental_source(db, rentals):
    matched = 0
    for sid, stamp, lag1, lag7 in db.execute(
        "SELECT station_id,date,rent_lag1,rent_lag7 FROM archive_v6_morning"
    ):
        day = date.fromisoformat(stamp)
        for lag, count in ((1, lag1), (7, lag7)):
            source_day = day - timedelta(days=lag)
            if count is not None and START <= source_day <= END:
                assert rentals.get(sid, {}).get(source_day) == count, (sid, source_day, count)
                matched += 1
    return matched


def read_station_days(db):
    source = db.execute(
        "SELECT station_id,date,hour,stock_min FROM stock "
        "WHERE date BETWEEN '2023-01-01' AND '2025-12-31' ORDER BY station_id,date,hour"
    )
    for sid, rows in groupby(source, key=lambda row: row[0]):
        days = {}
        for stamp, observations in groupby(rows, key=lambda row: row[1]):
            days[date.fromisoformat(stamp)] = stock = {}
            for _, _, hour, value in observations:
                if sid <= 0 or hour not in (7, 8, 9, 10, 17, 18, 19) or value is None or value < 0 or hour in stock:
                    raise ValueError(f"재고 원본 키 또는 값 오류 {sid} {stamp} {hour}")
                stock[hour] = value
        yield sid, days


def rows_for_station(sid, days, rentals, has_rentals, metadata, calendar):
    day_labels = {}
    for day, stock in days.items():
        min9, a9, b9 = make_label(stock, (7, 8, 9))
        min10, a10, b10 = make_label(stock, (7, 8, 9, 10))
        day_labels[day] = (sid, day, stock.get(7), min10, a10, stock.get(8),
                           stock.get(9), stock.get(10), min9, a9, b9, b10)
    for day in sorted(days):
        yesterday, week = day - timedelta(days=1), day - timedelta(days=7)
        target = day_labels[day]
        values = (rentals.get(yesterday), rentals.get(week),
                  day_labels[week][4] if week in day_labels else None,
                  days.get(yesterday, {}).get(17))
        reasons = tuple(status(d, v, available) for d, v, available in
                        zip((yesterday, week, week, yesterday), values,
                            (has_rentals, has_rentals, True, True)))
        history = (sid, day) + values + reasons
        snapshot, available = calendar.get(day, (None, None))
        matched = metadata.get(snapshot)
        merged = target + history[2:] + (matched or (None,) * len(META)) + (available if matched else None,)
        yield target, history, merged


def collect_metrics(station_counts):
    totals = defaultdict(list)
    for (label, year, sid), counts in station_counts.items():
        totals[label, year].append((sid, *counts))
    reports = []
    for period in ("전체", *YEARS):
        for label in LABELS:
            stations = sorted(totals[label, period], key=lambda row: (-row[2], row[0]))
            size = len(stations)
            top = (size + 9) // 10
            observed = sum(row[1] for row in stations)
            shortage = sum(row[2] for row in stations)
            pairs = ((shortage, observed),
                     (sum(row[2] * 5 >= row[1] * 4 for row in stations), size),
                     (sum(row[3] for row in stations), shortage),
                     (sum(row[2] for row in stations[:top]), shortage))
            for i, ((name, formula), (num, den)) in enumerate(zip(METRICS, pairs)):
                reports.append([period, "07–09" if label.endswith("09") else "07–10",
                                "기준 2" if "transition" in label else "기준 1",
                                name, num, den, num / den if den else None, formula,
                                "분모 0" if not den else "", top if i == 3 else None])
    return reports


def batch_export(destination, db, metadata, calendar, rents, has_rents):
    tables = ("target", "history_features", "merged_dataset")
    layouts = (TARGET, HISTORY, MERGED)
    label_indexes = [TARGET.index(field) for field in LABELS]
    stats = {t: Counter() for t in tables}
    by_year = Counter()
    availability = defaultdict(set)
    station_counts = defaultdict(lambda: [0, 0, 0])
    status_counts = Counter()
    samples = {t: defaultdict(list) for t in tables}
    unmatched = set()
    with ExitStack() as files:
        writers = [files.enter_context(pq.ParquetWriter(destination / (t + ".parquet"), schemas(fields),
                                                        compression="zstd"))
                   for t, fields in zip(tables, layouts)]
        csv_writers = {}
        for table, fields in zip(tables[:2], layouts[:2]):
            for year in YEARS:
                stream = files.enter_context((destination / f"{table}_{year}.csv").open(
                    "w", encoding="utf-8-sig", newline=""))
                writer = csv.writer(stream)
                writer.writerow(fields)
                csv_writers[table, year] = writer
        all_rows = (row for sid, days in read_station_days(db) for row in rows_for_station(
            sid, days, rents.get(sid, {}), has_rents, metadata.get(sid, {}), calendar))
        while batch := list(islice(all_rows, 50_000)):
            for target, history, merged in batch:
                sid, day, stock07 = target[:3]
                year = day.year
                by_year[year] += 1
                availability[year, "키"].add(day)
                if any(x is not None for x in (target[2], *target[5:8])):
                    availability[year, "아침"].add(day)
                if sid not in metadata:
                    unmatched.add(sid)
                for field, index in zip(LABELS, label_indexes):
                    val = target[index]
                    if val is not None:
                        for period in (year, "전체"):
                            counts = station_counts[field, period, sid]
                            counts[0] += 1
                            counts[1] += val
                            counts[2] += val and stock07 <= 2
                for feature, state in zip(FEATURES, history[-4:]):
                    status_counts[year, feature, state] += 1
                for name, row in zip(tables, (target, history, merged)):
                    if len(samples[name][year]) < 6 and (name == "history_features" or target[4] is not None):
                        samples[name][year].append(row)
            for name, fields, writer, rows in zip(tables, layouts, writers, zip(*batch)):
                columns = list(zip(*rows))
                schema = schemas(fields)
                arrow = pa.Table.from_arrays([pa.array(col, type=field.type)
                                              for col, field in zip(columns, schema)], schema=schema)
                writer.write_table(arrow)
                for field, column in zip(fields, arrow.columns):
                    stats[name][field] += column.null_count
                if name != "merged_dataset":
                    for row in rows:
                        csv_writers[name, row[1].year].writerow(row)
    return stats, by_year, availability, station_counts, status_counts, samples, unmatched


def verify_files(folder, by_year, expected_metrics):
    counts = defaultdict(lambda: [0, 0, 0])
    indexes = [TARGET.index(field) for field in LABELS]
    handles = [pq.ParquetFile(folder / f"{name}.parquet") for name in
               ("target", "history_features", "merged_dataset")]
    with ExitStack() as stack:
        readers = {}
        for name, fields in (("target", TARGET), ("history_features", HISTORY)):
            for year in YEARS:
                path = folder / f"{name}_{year}.csv"
                with path.open("rb") as raw:
                    assert raw.read(3) == b"\xef\xbb\xbf"
                handle = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))
                reader = csv.reader(handle)
                assert next(reader) == list(fields)
                readers[name, year] = reader
        last = (0, START)
        reread_years = Counter()
        for t, h, m in zip(*(f.iter_batches(batch_size=50_000) for f in handles), strict=True):
            columns = [[c.to_pylist() for c in b.columns] for b in (t, h, m)]
            for tr, hr, mr in zip(*(zip(*cols) for cols in columns), strict=True):
                sid, day, stock07 = tr[:3]
                assert (sid, day) > last and START <= day <= END
                assert tr[:2] == hr[:2] and mr == tr + hr[2:] + mr[-7:]
                last = sid, day
                reread_years[day.year] += 1
                stocks = tr[2], *tr[5:8]
                for length, minimum, any_label, transition in ((3, 8, 9, 10), (4, 3, 4, 11)):
                    window = stocks[:length]
                    truth = (None, None, None)
                    if all(v is not None for v in window):
                        truth = (min(window), int(any(v <= 2 for v in window)),
                                 int(window[0] > 2 and any(v <= 2 for v in window[1:])))
                    assert (tr[minimum], tr[any_label], tr[transition]) == truth
                for name, row in (("target", tr), ("history_features", hr)):
                    assert next(readers[name, day.year]) == ["" if x is None else str(x) for x in row]
                for label, idx in zip(LABELS, indexes):
                    if tr[idx] is not None:
                        for group in (day.year, "전체"):
                            count = counts[label, group, sid]
                            count[0] += 1
                            count[1] += tr[idx]
                            count[2] += int(tr[idx] == 1 and stock07 <= 2)
        assert reread_years == by_year
        assert all(next(r, None) is None for r in readers.values())
        assert all(f.metadata.num_rows == sum(by_year.values()) for f in handles)
    assert collect_metrics(counts) == expected_metrics


def old_files(project, prior):
    output = []
    for path in [project / "data/output/integrated_all.csv", *sorted((prior / "outputs").glob("*.csv"))]:
        if path.is_file():
            with path.open("rb") as handle:
                magic = handle.read(4).hex()
                handle.seek(0)
                lines = sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(8 << 20), b""))
            output.append([path.name, path.stat().st_size, max(0, lines - 1), "CSV", magic])
    return output


def display_metrics(metrics):
    return "\n".join(f"- {r[3]} {100*r[6]:.2f}% ({r[4]:,}/{r[5]:,})"
                     if r[6] is not None else f"- {r[3]} 산출 불가 (분모 0)"
                     for r in metrics if r[:3] == ["전체", "07–10", "기준 1"])


def main():
    parser = argparse.ArgumentParser(description="서울 따릉이 팀원 2 데이터 생성 및 검증")
    default_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--project", type=Path, default=default_root /
                        "2-google-colab-google-drive-python/outputs/Ddareungi_Data_Integration")
    parser.add_argument("--prior", type=Path, default=default_root / "2-1-target-07-0-1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--daily-rentals", type=Path, help="일별 집계 Parquet 또는 CSV (station_id,date,rent_count)")
    parser.add_argument("--node", default="node")
    parser.add_argument("--artifact-module", help="Codex 번들 artifact-tool 모듈 경로")
    args = parser.parse_args()
    db_path = args.project / "data/output/ddareungi.sqlite"
    out = args.output.resolve()
    if out == args.project.resolve() or args.project.resolve() in out.parents or args.prior.resolve() in out.parents:
        parser.error("원본 프로젝트와 다른 출력 경로를 사용하세요")
    out.mkdir(parents=True, exist_ok=True)
    (out / "docs").mkdir(exist_ok=True)
    db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    metadata, calendar, station_checks, changes = load_metadata(db)
    print("실제 일별 대여 집계와 기존 V6 연결값을 대조하는 중", flush=True)
    rentals = load_rentals(args.daily_rentals, db)
    rental_matches = audit_rental_source(db, rentals)
    print("재고를 대여소별·날짜별로 집계하는 중", flush=True)
    result = batch_export(out, db, metadata, calendar, rentals, True)
    stats, totals, dates, counts, reasons, samples, unmatched = result
    metrics = collect_metrics(counts)
    stations = [(sid, *next(reversed(metadata[sid].values()))) if sid in metadata else
                (sid, None, None, None, None, None, None) for sid in sorted(metadata.keys() | unmatched)]
    with (out / "station_info.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(STATION)
        writer.writerows(stations)
    with (out / "station_info.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        assert next(reader) == list(STATION)
        for observed, row in zip(reader, stations, strict=True):
            assert observed == ["" if x is None else str(x) for x in row]
    with (out / "docs/station_changes.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["station_id", "previous_snapshot", "snapshot", "column", "previous_value", "value"])
        writer.writerows(changes)
    print("Parquet·CSV 재읽기 및 라벨과 지표 독립 검산 중", flush=True)
    verify_files(out, totals, metrics)
    prior_mismatch = db.execute(
        "SELECT count(*) FROM commute_labels WHERE commute='morning' AND old_10 IS NOT NULL"
    ).fetchone()[0]
    assert prior_mismatch == sum(r[5] for r in metrics if r[:4] == ["전체", "07–10", "기준 1", METRICS[0][0]])
    audit_lags(out, db, rentals)
    old = old_files(args.project, args.prior)
    preview = []
    for name, layout in (("target", TARGET), ("history_features", HISTORY),
                         ("merged_dataset", MERGED), ("station_info", STATION)):
        sample = stations[:18] if name == "station_info" else sum(samples[name].values(), [])
        count = len(stations) if name == "station_info" else sum(totals.values())
        missing = (Counter({field: sum(row[i] is None for row in stations)
                            for i, field in enumerate(layout)}) if name == "station_info" else stats[name])
        preview.append([name, count, list(layout), list(sample),
                        [[field, missing[field], FIELDS[field]] for field in layout]])
    coverage = [[yr, totals[yr], len(dates[yr, "키"]), len(dates[yr, "아침"]),
                 (date(yr+1, 1, 1) - date(yr, 1, 1)).days - len(dates[yr, "아침"])]
                for yr in YEARS]
    payload = {"metrics": metrics, "preview": preview, "coverage": coverage, "old": old,
               "rental_matches": rental_matches,
               "rental_source_rows": sum(map(len, rentals.values())),
               "reasons": [[*key, val] for key, val in sorted(reasons.items())],
               "station_checks": list(station_checks.items()),
               "changes": [[str(v) if isinstance(v, date) else v for v in row] for row in changes],
               "missing_dates": [[yr, (date(yr,1,1) + timedelta(days=i)).isoformat()]
                                 for yr in YEARS for i in range((date(yr+1,1,1)-date(yr,1,1)).days)
                                 if (date(yr,1,1) + timedelta(days=i)) not in dates[yr, "아침"]]}
    with tempfile.TemporaryDirectory(dir=out) as temp:
        spec = Path(temp) / "sheets.json"
        spec.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        cmd = [args.node, str(Path(__file__).with_name("workbooks.mjs")), str(spec), str(out)]
        if args.artifact_module:
            cmd.append(args.artifact_module)
        subprocess.run(cmd, check=True)
    write_reports(out, payload, totals, unmatched, metrics, args.daily_rentals)
    print(f"완료 {sum(totals.values()):,}행", flush=True)


def audit_lags(folder, db, rentals):
    # Compare each saved station against a fresh source query and exact calendar-date lookup.
    source = iter(read_station_days(db))
    current = None
    history = pq.ParquetFile(folder / "history_features.parquet")
    for batch in history.iter_batches(batch_size=50_000):
        for sid, day, rent1, rent7, shortage7, stock17, *states in zip(*(c.to_pylist() for c in batch.columns)):
            if sid != current:
                current, days = next(source)
                assert sid == current
            d1, d7 = day - timedelta(days=1), day - timedelta(days=7)
            assert day in days
            weeks = days.get(d7, {})
            previous = days.get(d1, {})
            expected_shortage = (int(any(weeks[h] < 3 for h in (7,8,9,10)))
                                 if all(h in weeks for h in (7,8,9,10)) else None)
            rents = rentals.get(sid, {})
            assert (rent1, rent7, shortage7, stock17) == (rents.get(d1), rents.get(d7),
                                                          expected_shortage, previous.get(17))
            for d, v, state, exists in zip((d1,d7,d7,d1), (rent1,rent7,shortage7,stock17),
                                           states, (True, True, True, True)):
                assert state == status(d, v, exists)
    assert next(source, None) is None


def write_reports(out, data, totals, unmatched, metrics, rental_path):
    shares = display_metrics(metrics)
    rent_note = ("Drive의 rent_daily_v2.parquet 일별 대여 집계를 사용했습니다." if rental_path else
                 "기존 V6의 대여 피처에서 집계일을 역산해 확보된 일별 대여량을 사용했습니다.")
    (out / "단톡방_공유용.txt").write_text(
        f"따릉이 팀원 2 결과 공유\n2023~2025년 {sum(totals.values()):,} 대여소·일\n"
        f"기본 라벨은 07·08·09·10시대가 모두 관측된 날에 해당 시간 중 2대 이하 여부입니다.\n{shares}\n"
        f"07시 값은 해당 시간대 실제 관측 최솟값입니다. {rent_note}\n"
        "팀 학습용은 merged_dataset.parquet, 검토용은 부족비율_분석.xlsx와 데이터_미리보기.xlsx입니다. "
        "README의 학습 입력 목록을 그대로 사용하고, shortage가 빈 행은 지도학습에서 제외해 주세요.\n",
        encoding="utf-8-sig")
    lines = ["# 데이터 검증", "", "## 1차 데이터 검증", "",
             "서울시 실제 시간대별 재고를 기존 Python 취합 SQLite에서 읽었습니다. 원본 분기 압축 12개의 검증 기록은 기존 프로젝트 docs/raw_verification.txt와 docs/audit_final.md에 있습니다.",
             "자료 https://data.seoul.go.kr/dataList/OA-22382/F/1/datasetView.do",
             "공유 폴더 https://drive.google.com/drive/folders/1QPjRw1UlmnFHXXLacuKTRD05D4jJcc_a",
             "조회 기준은 적어도 하나의 07·08·09·10·17·18·19시대 실제 기록이 있는 대여소·일입니다. 개통·폐쇄일을 모르는 대여소의 미관측 행은 생성하지 않았습니다.",
             "", "| 연도 | 대여소·일 | 대상 시각 관측일 | 아침 관측일 | 아침 전부 미관측일 |",
             "|---|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join([str(row[0]), *(f"{x:,}" for x in row[1:])]) + " |" for row in data["coverage"]]
    lines += ["", f"반기 메타데이터 6개 모두에서 누락된 재고 대여소 번호 {len(unmatched):,}개. station_info.csv에 번호와 빈 메타데이터로 보존했습니다.",
              f"대여소별 스냅샷 필드 변경 {len(data['changes']):,}건. 상세는 station_changes.csv에 있습니다.",
              *[f"- {name} {num:,}" for name, num in data["station_checks"]],
              "", "## 2차 머신러닝 검증", "",
              "전체 출력 라벨을 시간별 재고에서 다시 계산해 대조했습니다. 기본 라벨의 완전 관측 행 수를 기존 통합 라벨과 대조했습니다. 전날과 7일 전 값을 원본 SQLite 날짜 키로 다시 조회해 전체 행을 검증했습니다.",
              "당일 재고와 비교 라벨은 모델 입력에서 제외합니다. 대여소 반기 자료는 기존 프로젝트의 공개 가능일 기준으로 전날까지 쓸 수 있는 스냅샷만 연결했습니다.",
              rent_note,
              f"일별 대여량 키 {data['rental_source_rows']:,}개. 날짜를 역산한 기존 V6의 비결측 값 {data['rental_matches']:,}개를 전수 대조했습니다.",
              "Colab에서 대여 건을 실제 대여일과 대여소로 합산한 뒤 달력 날짜를 1일 및 7일 이동한 것을 코드에서 확인했습니다.",
              "일별 집계 https://drive.google.com/file/d/13yl2iZfIBDmb0Spu7l2O5R5rOSaIN8OF/view",
              "Colab 코드 https://drive.google.com/file/d/1b3wvaAcq0ciNT9cad46iUDrODN4-qiv6/view",
              "Drive 연간 개별 대여 이력 ZIP은 1.78~2.10GB이며 연결의 256MiB 제한을 초과했습니다. 개별 거래 단위 재집계는 미검증입니다.",
              "", "| 연도 | 피처 | 상태 | 건수 |", "|---|---|---|---:|",
              *[f"| {yr} | {field} | {state} | {count:,} |" for yr,field,state,count in data["reasons"]],
              "", "## 3차 파일 검증", "",
              "Parquet 3개, 연도별 CSV 6개, 대여소 CSV를 Python에서 다시 읽고 비교했습니다. 대여소·일 순서, 연도별 건수와 세 데이터 키를 확인했습니다. 네 지표를 Parquet에서 다시 집계해 분자·분모를 대조했습니다.",
              "", "## 이전 엑셀 열기 문제", "",
              "이전 팀원 2 산출물에서 실제로 확인된 파일은 CSV입니다. 당시 오류가 발생한 특정 XLSX는 확보하지 못해 그 파일의 손상 여부를 판정할 수 없습니다. 아래 파일은 시트 행 한도를 초과합니다. XLSX에서 헤더를 쓰면 최대 데이터 행 수는 1,048,575개입니다.",
              "", "| 파일 | 바이트 | 데이터 행 | 형식 | 앞 4바이트(hex) |", "|---|---:|---:|---|---|"]
    lines += [f"| {n} | {b:,} | {r:,} | {f} | {magic} |" for n,b,r,f,magic in data["old"]]
    lines += ["", "대용량 본체는 Parquet과 UTF-8-SIG 연도별 CSV입니다. Excel은 분석·미리보기 용도입니다.",
              "", "## 기본 부족 지표", "", shares, ""]
    (out / "docs/data_check.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
