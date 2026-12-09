"""Create a station-by-snapshot KMA grid mapping (not a daily history).

Run from the repo root: python src/make_station_grid.py
Optional paths: --station-dir ... --forecast ... --out ...
Optional rental ID list: --rent-ids <CSV with station_id column>
"""
from pathlib import Path
import argparse
import re
import tempfile
import numpy as np
import pandas as pd
from pyproj import Proj

ROOT = Path(__file__).resolve().parent
if ROOT.name == 'src':
    ROOT = ROOT.parent
MONTHS = {f'{y}-{m:02d}' for y in (2023, 2024, 2025) for m in (6, 12)}
P = Proj(proj='lcc', lat_1=30, lat_2=60, lat_0=38, lon_0=126,
         R=6371008.77, units='m')


def clean_header(value):
    return re.sub(r'\s+', '', str(value))


def source_month(path):
    m = re.search(r'(?:20)?(23|24|25)\s*\.\s*(0?6|12)\s*월', path.name)
    return f'20{m.group(1)}-{int(m.group(2)):02d}' if m else None


def read_station(path, month):
    raw = pd.read_excel(path, header=None, dtype=str, keep_default_na=False)
    # Header may span several rows; identify columns from actual header cells.
    candidates = {'station_id': {'대여소번호'}, 'latitude': {'위도'},
                  'longitude': {'경도'}, 'station_name': {'보관소(대여소)명', '대여소명'},
                  'installed_at': {'설치시기', '설치일자'}}
    found = {}
    for i, row in raw.head(15).iterrows():
        for j, value in enumerate(row):
            v = clean_header(value)
            for k, options in candidates.items():
                if v in options and k not in found:
                    found[k] = (i, j)
    required = {'station_id', 'latitude', 'longitude'}
    if not required <= found.keys():
        raise ValueError(f'{path.name}: 제목 확인 실패 {found}')
    start = max(i for i, _ in found.values()) + 1
    block = raw.iloc[start:]
    df = pd.DataFrame({k: block.iloc[:, j] for k, (_, j) in found.items()})
    for optional in ['station_name', 'installed_at']:
        if optional not in df:
            df[optional] = ''
    df['station_id'] = df['station_id'].astype('string')
    # No numeric conversion, prefix removal, or zero padding of station IDs.
    # Blank header/separator rows have neither ID nor coordinates/name.
    df = df.loc[df[['station_id','latitude','longitude','station_name']]
                .apply(lambda col: col.astype(str).str.strip().ne('')).any(axis=1)].copy()
    if df.empty:
        raise ValueError(f'{path.name}: 대여소 데이터 없음')
    if df['station_id'].str.strip().eq('').any():
        raise ValueError(f'{path.name}: ID 없는 행 확인 필요')
    if df['station_id'].ne(df['station_id'].str.strip()).any():
        raise ValueError(f'{path.name}: ID 공백 확인 필요 (자동 수정 안 함)')
    df['source_month'] = month
    df['source_file'] = path.name
    for col in ['latitude','longitude']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    # Broad Seoul-area sanity bound, not an administrative boundary check.
    ok = df.latitude.between(37.3, 37.8) & df.longitude.between(126.6, 127.3)
    df['nx'] = pd.Series(pd.NA, index=df.index, dtype='Int64')
    df['ny'] = pd.Series(pd.NA, index=df.index, dtype='Int64')
    if ok.any():
        x, y = P(df.loc[ok, 'longitude'].to_numpy(), df.loc[ok, 'latitude'].to_numpy())
        df.loc[ok,'nx'] = np.floor(x/5000 + 43 + .5).astype('int64')
        df.loc[ok,'ny'] = np.floor(y/5000 + 136 + .5).astype('int64')
    df['location_status'] = np.where(ok, 'ok', 'invalid_or_missing_coordinates')
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--station-dir', type=Path, default=ROOT/'data/raw/station')
    parser.add_argument('--forecast', type=Path, default=ROOT/'data/interim/forecast.csv')
    parser.add_argument('--out', type=Path, default=ROOT/'data/interim/station_grid_output')
    parser.add_argument('--rent-ids', type=Path)
    a = parser.parse_args()
    files = {}
    for p in a.station_dir.glob('*.xlsx'):
        month = source_month(p)
        if month:
            if month in files:
                raise ValueError(f'중복 기준월 파일: {month}')
            files[month] = p
    if set(files) != MONTHS:
        raise ValueError(f'반기별 파일 누락: {sorted(MONTHS-set(files))}')
    mapping = pd.concat([read_station(files[m], m) for m in sorted(MONTHS)], ignore_index=True)
    key = ['station_id', 'source_month']
    # Preserve different snapshots; only identical rows within one snapshot may be deduplicated.
    before = len(mapping)
    mapping = mapping.drop_duplicates().copy()
    if mapping.duplicated(key).any():
        print(mapping.loc[mapping.duplicated(key, keep=False), key+['latitude','longitude']].to_string(index=False))
        raise ValueError('같은 기준월에 동일 ID의 상충 기록 존재: 원본 확인 필요')
    weather = pd.read_csv(a.forecast, usecols=['nx','ny'])
    if weather.isna().any().any():
        raise ValueError('예보 격자 키에 결측이 있습니다.')
    grids = set(map(tuple, weather.drop_duplicates().to_numpy()))
    mapping['grid_in_forecast'] = pd.array([pd.NA if pd.isna(x) or pd.isna(y) else (int(x),int(y)) in grids
                                           for x,y in zip(mapping.nx,mapping.ny)], dtype='boolean')
    valid = mapping.dropna(subset=['nx','ny'])
    changed_ids = set(valid.drop_duplicates(['station_id','nx','ny']).groupby('station_id').size().loc[lambda s:s>1].index)
    mapping['grid_changed_between_snapshots'] = mapping.station_id.isin(changed_ids)
    mapping = mapping[['station_id','station_name','latitude','longitude','nx','ny','source_month','installed_at',
                       'source_file','location_status','grid_in_forecast','grid_changed_between_snapshots']]
    mapping = mapping.sort_values(key)
    issues = mapping.loc[mapping['grid_in_forecast'].ne(True).fillna(True)].copy()
    outputs = {'station_grid.csv': mapping, 'station_grid_issues.csv': issues,
               'station_grid_changes.csv': mapping.loc[mapping['grid_changed_between_snapshots']]}
    if a.rent_ids:
        rents = pd.read_csv(a.rent_ids, dtype={'station_id':'string'}, keep_default_na=False)
        ids = set(rents.station_id)-{''}
        known = set(mapping.station_id)
        outputs['rent_ids_unmatched.csv'] = pd.DataFrame({'station_id':sorted(ids-known)})
        print('대여이력 ID 수:',len(ids), '/ 매핑 ID와 정확히 일치:',len(ids&known), '/ 미일치:',len(ids-known))
    else:
        print('[미검증] 실제 대여이력 ID와 일치 여부는 별도 검사 필요')
    a.out.mkdir(parents=True, exist_ok=True)
    if any((a.out/name).exists() for name in outputs):
        raise FileExistsError('기존 결과 보존: 출력 폴더를 바꾸거나 기존 결과를 백업하세요.')
    # Finish writing all temporary files before publishing outputs.
    with tempfile.TemporaryDirectory(dir=a.out) as folder:
        tmp = Path(folder)
        for name, df in outputs.items():
            df.to_csv(tmp/name, index=False, encoding='utf-8-sig', na_rep='')
        for name in outputs:
            (tmp/name).replace(a.out/name)
    print('\n[기준월별 대여소 수]')
    print(mapping.groupby('source_month').size().to_string())
    print('전체 매핑 행:',len(mapping))
    print('고유 대여소 ID:',mapping.station_id.nunique())
    print('제거한 완전 동일 행:',before-len(mapping))
    print('사용된 격자:',valid[['nx','ny']].drop_duplicates().shape[0])
    print('기상예보 격자 수:',len(grids))
    print('좌표 오류 행:',mapping['nx'].isna().sum())
    print('예보 범위 밖 행:',mapping.grid_in_forecast.eq(False).sum())
    print('격자 변동 ID:',len(changed_ids))
    print('저장 위치:',a.out)
    print('주의: source_month는 원본 기준월입니다. 날짜별 적용 기간 또는 실제 이전일을 뜻하지 않습니다.')

if __name__ == '__main__':
    main()
