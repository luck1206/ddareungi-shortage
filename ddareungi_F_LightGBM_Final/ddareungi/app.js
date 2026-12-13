const byId=id=>document.getElementById(id);
const map=byId('map'), tiles=byId('tiles'), pins=byId('pins'), results=byId('results'), dateInput=byId('date'),boundaryCanvas=byId('seoul-boundary');
const SEOUL_NORTHWEST=[37.701456,126.764483],SEOUL_SOUTHEAST=[37.428808,127.183540];
const MAX_ZOOM=18,PAGE_SIZE=50,PLAN_KEY='ddareungi-F-plan-v1';
let topK=50;
const effectiveK=()=>Math.min(topK,stations.length);
let evaluation=null,evaluationLoading=false,researchLoaded=false,researchOpen=false;
let boundary,mapMode='outline',stations=[],filter='top',showWeather=false,selectedId=null,visibleLimit=PAGE_SIZE,viewportSize,zoom=10,overviewZoom=10,center=seoulCenter(),metadata=null,payload=null,mode='replay',day='',loading=false,requestNumber=0,planByDate={};
try{planByDate=JSON.parse(localStorage.getItem(PLAN_KEY))||{}}catch{}
const filters=new Map();
const LABEL={dow:'요일',month:'월',is_weekend:'주말 여부',is_holiday:'공휴일 여부',docks:'거치대 수',rent_d1:'전날 출근 대여량',rent_d7:'7일 전 출근 대여량',y_d7:'7일 전 부족 전환',stock17_d1:'전날 17시대 재고',fcst_temp:'평균 기온',fcst_rain:'강수량 합계',fcst_pop:'최대 강수확률',retention:'출근 수요 유지율',short_rate_dow:'요일별 과거 부족률',short_rate_all:'전체 과거 부족률'};
const planKey=()=>day+':'+(payload?.artifact_sha256?.['F_LightGBM.joblib']||'unverified');
const fmt=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—';
const pct=x=>Number.isFinite(x)?fmt(x*100,1)+'%':'—';
function project(lat, lon) {
  const size = 256 * 2 ** zoom;
  return {
    x: (lon + 180) / 360 * size,
    y: (1 - Math.asinh(Math.tan(lat * Math.PI / 180)) / Math.PI) / 2 * size
  };
}

function seoulCenter() {
  const nw = project(...SEOUL_NORTHWEST);
  const se = project(...SEOUL_SOUTHEAST);
  return {x: (nw.x + se.x) / 2, y: (nw.y + se.y) / 2};
}

function limitToSeoul(position) {
  const nw = project(...SEOUL_NORTHWEST);
  const se = project(...SEOUL_SOUTHEAST);
  return {
    x: Math.max(nw.x, Math.min(se.x, position.x)),
    y: Math.max(nw.y, Math.min(se.y, position.y))
  };
}

function makeButton(label, handler) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.addEventListener('click', handler);
  return button;
}


for(const [v,label] of [['top','상위 50'],['risk','부족 분류'],['all','전체'],['plan','재배치 후보']]){const b=makeButton(label,()=>{filter=v;showWeather=false;visibleLimit=PAGE_SIZE;results.scrollTop=0;render()});filters.set(v,b);byId('filters').append(b)}
const weatherButton=makeButton('날씨',()=>{showWeather=true;render()});byId('filters').append(weatherButton);
async function readJSON(path){const r=await fetch(path,{cache:'no-store'});const d=await r.json();if(!r.ok)throw Error(d.message||'HTTP '+r.status);return d}
function normalize(v){return String(v??'').trim().toLowerCase().replace(/\s+/g,'')}
function plannedIds(){return new Set(Array.isArray(planByDate[planKey()])?planByDate[planKey()]:[])}
function shownStations(){const q=normalize(byId('query').value),gu=byId('district').value,planned=plannedIds();return stations.filter(s=>(!gu||s.district===gu)&&(filter!=='top'||s.rank<=topK)&&(filter!=='risk'||s.prediction===1)&&(filter!=='plan'||planned.has(s.id))&&normalize(s.name+s.district+s.id).includes(q))}
function listedStations(shown){return shown}
function changePlan(id){const ids=plannedIds();if(ids.has(id))ids.delete(id);else ids.add(id);planByDate[planKey()]=[...ids];try{localStorage.setItem(PLAN_KEY,JSON.stringify(planByDate))}catch{}render()}
function csvCell(value){const s=String(value??'');return '"'+(/^[=+@\-\t\r\n]/.test(s.trimStart())?"'"+s:s).replaceAll('"','""')+'"'}
function exportPlan(){const ids=plannedIds(),rows=stations.filter(s=>ids.has(s.id));if(!rows.length)return;const csv=[['예측일','모드','모델','서울 순위','대여소 번호','대여소명','자치구','부족 위험 점수','부족 전환 분류','유지율','POP','기온','강수량'],...rows.map(s=>[day,payload.mode,payload.model,s.rank,s.id,s.name,s.district,s.score,s.prediction,s.retention,s.fcst_pop,s.fcst_temp,s.fcst_rain])].map(r=>r.map(csvCell).join(',')).join('\r\n');const u=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=u;a.download='따릉이-재배치-후보-'+day+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
function statusLabel(s){return {low:`상위 ${topK} 점검`,mid:'부족 전환 예측',high:'기준 미만',unknown:'자료 없음'}[s.status]}
function hasCoordinates(s){return Number.isFinite(s.lat)&&Number.isFinite(s.lon)}
function selectStation(s,fromMap){selectedId=selectedId===s.id?null:s.id;if(selectedId){if(!fromMap&&zoom>overviewZoom&&hasCoordinates(s))center=limitToSeoul(project(s.lat,s.lon));visibleLimit=Math.max(visibleLimit,shownStations().findIndex(x=>x.id===s.id)+1)}render();if(selectedId&&fromMap)results.querySelector('[aria-pressed="true"]')?.scrollIntoView({block:'nearest'})}
function stationRow(s,planned){const b=makeButton('',()=>selectStation(s,false));b.className='station';b.dataset.id=s.id;b.setAttribute('aria-pressed',s.id===selectedId);b.innerHTML='<span><strong></strong><small></small></span><span class="measure"><span class="status"></span><b></b><small class="estimated-stock"></small></span>';b.querySelector('strong').textContent=s.name;b.querySelector('small').textContent=`서울 ${s.rank}위 · ${s.district} · #${s.id}${planned.has(s.id)?' · 후보에 담김':''}`;b.querySelector('.status').classList.add(s.status);b.querySelector('.status').textContent=statusLabel(s);b.querySelector('b').textContent=fmt(s.score);b.querySelector('.estimated-stock').textContent=`유지율 ${pct(s.retention)} · POP ${Number.isFinite(s.fcst_pop)?fmt(s.fcst_pop,0)+'%':'—'}`;if(evaluation){const truth=document.createElement('small');truth.className='actual-row';truth.textContent=`실제 ${s.y?'부족 발생':'미발생'} · ${s.prediction===s.y?'분류 일치':'분류 불일치'}`;b.querySelector('.measure').append(truth)}return b}
function renderWeather(selected,shown){const w=byId('weather-forecast');w.hidden=!showWeather;results.hidden=showWeather;byId('right-title').textContent=showWeather?'출근 시간대 기상예보':'재배치 우선순위';weatherButton.setAttribute('aria-pressed',showWeather);if(!showWeather)return;const s=selected;byId('weather-message').textContent=s?`${s.name} · 격자 (${s.nx}, ${s.ny}) · ${day}`:'대여소를 지도 또는 목록에서 선택한 뒤 날씨를 눌러 주세요.';const items=s?[['평균 기온',Number.isFinite(s.fcst_temp)?fmt(s.fcst_temp,1)+'°C':'—'],['강수량 합계',Number.isFinite(s.fcst_rain)?fmt(s.fcst_rain,1)+' mm':'—'],['최대 강수확률',Number.isFinite(s.fcst_pop)?fmt(s.fcst_pop,0)+'%':'—'],['예보 발표','전날 17:00']]:[];byId('weather-hours').replaceChildren(...items.map(([a,b])=>{const el=document.createElement('div');el.className='weather-hour';const title=document.createElement('small');title.textContent=a;const val=document.createElement('strong');val.style.display='block';val.textContent=b;el.append(title,val);return el}))}
function render(){filters.get('top').textContent=`상위 ${topK}`;byId('map-top-label').textContent=`상위 ${topK}`;for(const b of byId('k-presets').querySelectorAll('button'))b.setAttribute('aria-pressed',String(Number(b.dataset.k)===topK));byId('name-coverage').textContent=payload?`명칭 연결 ${payload.named_count??0}/${stations.length.toLocaleString()}곳 · 2025-06 스냅샷 (확인 안 된 곳은 번호만)`:'명칭: 기존 팀 2025-06 스냅샷 기준';const shown=shownStations(),planned=plannedIds(),s=shown.find(s=>s.id===selectedId);if(!s)selectedId=null;const count=stations.filter(x=>planned.has(x.id)).length;byId('plan-count').textContent=`재배치 후보 ${count}곳`;byId('export').disabled=!count;for(const [v,b] of filters)b.setAttribute('aria-pressed',!showWeather&&v===filter);byId('station-count').textContent=`전체 예측 ${stations.length.toLocaleString()}곳 · 선택 범위 ${shown.length.toLocaleString()}곳 · 위험 점수순`;byId('map-summary').textContent=`${byId('district').value||'모든 자치구'} · ${shown.filter(hasCoordinates).length.toLocaleString()}곳 지도 표시 · 선택 범위 ${shown.length.toLocaleString()}곳`;const scroll=results.scrollTop;results.replaceChildren(...shown.slice(0,visibleLimit).map(s=>stationRow(s,planned)));if(shown.length>visibleLimit){const b=makeButton('대여소 더 보기',()=>{visibleLimit+=PAGE_SIZE;render()});b.className='result-more';results.append(b)}if(!shown.length){const el=document.createElement('p');el.className='empty';el.textContent=loading?'자료 확인 중…':payload?'선택 조건에 맞는 대여소가 없습니다.':'예측 자료가 없습니다. 날짜 및 입력 자료를 확인해 주세요.';results.append(el)}results.scrollTop=scroll;byId('selection').hidden=!s||showWeather;if(s){byId('selected-name').textContent=`${s.name} · 서울 ${s.rank}위`;byId('selected-address').textContent=`${s.district} · #${s.id} · 격자 (${s.nx??'—'}, ${s.ny??'—'}) · ${s.name_source||'명칭 미확인'}`;byId('selected-details').textContent=`${statusLabel(s)} · POP ${Number.isFinite(s.fcst_pop)?fmt(s.fcst_pop,0)+'%':'—'}`;byId('actual-y').textContent=evaluation?'실제 부족 전환: '+(s.y?'발생(1)':'미발생(0)')+' · '+(s.prediction===s.y?'분류 일치':'분류 불일치'):'실제 결과 비공개 · 평가 단계에서 확인';byId('selected-capacity').textContent=Number.isFinite(s.docks)?s.docks+'개':'—';byId('selected-percent').textContent=fmt(s.score);byId('selected-minimum').textContent=pct(s.retention);byId('plan-toggle').textContent=planned.has(s.id)?'후보에서 빼기':'재배치 후보 추가';const sh=byId('shap-values');sh.replaceChildren();if(s.explanation){const note=document.createElement('small');note.textContent='로그오즈 기준 · 양수는 위험 증가, 음수는 위험 감소 방향 · 기준 로그오즈 '+fmt(s.explanation.base)+' · 원점수 '+fmt(s.raw_score);sh.append(note);for(const [k,v] of Object.entries(s.explanation.features).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))){const row=document.createElement('div');row.className='shap-row';const l=document.createElement('span'),r=document.createElement('strong');l.textContent=LABEL[k]||k;r.textContent=(v>0?'+':'')+fmt(v);r.className=v>=0?'shap-pos':'shap-neg';row.append(l,r);sh.append(row)}}byId('feature-values').textContent=payload.features.map(k=>`${LABEL[k]||k}: ${['retention','short_rate_dow','short_rate_all'].includes(k)?pct(s[k]):fmt(s[k])}`).join('\n')}
renderWeather(s,shown);drawMap(shown);byId('k-total').textContent=payload?payload.scored_count.toLocaleString()+'곳':'—';byId('k-risk').textContent=payload?stations.filter(s=>s.prediction===1).length.toLocaleString()+'곳':'—';byId('k-top').textContent=payload?effectiveK()+'곳':'—';byId('k-error').textContent=payload?fmt(payload.threshold,2):'—';byId('reveal-evaluation').disabled=!payload||loading||evaluationLoading;byId('run-prediction').disabled=!metadata||!day||loading;byId('go-evaluation').disabled=!payload||loading||evaluationLoading;}
function setResearch(open){
  researchOpen=open;byId('toggle-research').setAttribute('aria-expanded',String(open));
  byId('toggle-research').textContent=open?'공식 연구 결과 닫기':'공식 연구 결과 보기';
  byId('record-panel').hidden=!open||!researchLoaded;byId('analysis').hidden=!open||!researchLoaded;
}
function hideEvaluation(){
  evaluation=null;evaluationLoading=false;for(const id of ['baseline-table','custom-top-table'])byId(id).replaceChildren();for(const s of stations)delete s.y;
  byId('eval-content').hidden=true;byId('eval-error').textContent='';byId('daily-top-table').replaceChildren();for(const id of ['eval-top','eval-top-pct','eval-positive','eval-ap','eval-f1','eval-tp','eval-fp','eval-fn','eval-tn','eval-rates','eval-caption'])byId(id).textContent='—';byId('eval-hit-bar').style.width='0%';
  byId('reveal-evaluation').textContent='실제 결과 확인하기';
  byId('eval-note').textContent=payload?'F 모델 예측이 완료되었습니다. 실제 부족 여부를 공개하여 결과를 비교하세요.':'예측을 먼저 실행한 후 실제 부족 여부를 공개할 수 있습니다. 대상일 정답은 모델 입력에 포함되지 않습니다. 이전 날짜의 실제 이력은 이후 날짜의 피처로 사용할 수 있습니다.';
}
function setStage(stage,hint){byId('stage-display').textContent=stage;byId('stage-hint').textContent=hint;}
function selectDate(value){
  if(!metadata||!value)return;
  const date=new Date(value+'T00:00:00Z');
  if(!/^2025-\d{2}-\d{2}$/.test(value)||!Number.isFinite(date.getTime())||date.toISOString().slice(0,10)!==value){byId('date-message').textContent='2025년의 유효한 날짜만 선택하세요.';dateInput.value=day;return;}
  ++requestNumber;day=value;dateInput.value=day;stations=[];payload=null;loading=false;selectedId=null;visibleLimit=PAGE_SIZE;showWeather=false;
  hideEvaluation();setResearch(false);byId('date-message').classList.remove('missing');
  date.setUTCDate(date.getUTCDate()-1);
  byId('cutoff-display').textContent=date.toISOString().slice(0,10)+' 18:00';byId('target-display').textContent=day+' 07~10시대';
  setStage('01 · 날짜 선택','실제 정답 비공개');
  byId('date-message').textContent=metadata.missing?.length?'공식 F 자료 미연결: '+metadata.missing.join(', ')+' · 입력 파일 준비 후 ↻ 또는 예측 실행을 눌러 주세요.':'예측 대상일을 선택했습니다. F 모델 예측 실행을 누르면 공식 15개 입력 변수로 위험 점수를 계산합니다.';
  if(metadata.missing?.length)byId('date-message').classList.add('missing');
  results.setAttribute('aria-busy','false');byId('previous').disabled=day==='2025-01-01';byId('next').disabled=day==='2025-12-31';render();resetMap();
}
async function runPrediction(){
  if(!metadata||!day||loading)return;
  const value=day,req=++requestNumber;stations=[];payload=null;loading=true;selectedId=null;visibleLimit=PAGE_SIZE;showWeather=false;hideEvaluation();setResearch(false);
  byId('date-message').classList.remove('missing');byId('date-message').textContent='공식 F 모델 입력 확인 및 예측 검증 중…';setStage('02 · 예측 실행 중','정답은 입력하지 않습니다.');results.setAttribute('aria-busy','true');render();
  try{const d=await readJSON('api/day?date='+encodeURIComponent(value));if(req!==requestNumber)return;
    if(d.date!==day||d.model!=='F_LightGBM'||d.mode!=='replay'||d.threshold!==.65||d.reference_match!==true||d.reference_commit!==metadata.reference_commit||JSON.stringify(d.features)!==JSON.stringify(Object.keys(LABEL))||!Array.isArray(d.stations)||'top_hits' in d||'actual_positives' in d||d.stations.some(s=>'y' in s))throw Error('공식 F 예측 응답 형식 오류');
    payload=d;stations=d.stations.map(s=>({...s,id:String(s.station_id),name:s.station_name,district:s.gu,status:s.rank<=topK?'low':s.prediction===1?'mid':'high'}));
    const district=byId('district');const keep=district.value;district.replaceChildren(new Option('모든 자치구',''),...[...new Set([...metadata.districts,...stations.map(s=>s.district)])].sort().map(x=>new Option(x,x)));district.value=keep;
    byId('date-message').textContent=`F 모델 예측 완료 · ${d.scored_count.toLocaleString()}곳 · 임계값 0.65 · 공식 점수 및 TreeSHAP 합 검증 통과\n결측 포함 ${d.missing_input_rows}행 (공식 방식) · 지도 좌표 ${stations.filter(hasCoordinates).length.toLocaleString()}곳 · 대상일 정답은 예측 입력에 사용하지 않았습니다.`;
    setStage('02 · 예측 완료','위험 지도와 SHAP 확인 후 실제 결과 공개');hideEvaluation();
  }catch(e){if(req!==requestNumber)return;byId('date-message').classList.add('missing');byId('date-message').textContent=value+' · 공식 F 재추론 불가: '+e.message;setStage('01 · 예측 대기','해당 날짜 또는 입력 자료를 확인해 주세요.');}
  finally{if(req===requestNumber){loading=false;results.setAttribute('aria-busy','false');render();resetMap();}}
}
async function revealEvaluation(){
  if(!payload||loading||evaluationLoading)return;
  if(evaluation){hideEvaluation();setStage('02 · 예측 완료','실제 결과 숨김');render();return;}
  const req=requestNumber;const value=day;evaluationLoading=true;byId('eval-error').textContent='실제 정답과 예측 결과 비교 중…';render();
  try{const d=await readJSON('api/evaluation?date='+encodeURIComponent(value));if(req!==requestNumber||!payload)return;
    if(d.date!==day||d.model!==payload.model||d.scored_count!==stations.length||JSON.stringify(d.artifact_sha256)!==JSON.stringify(payload.artifact_sha256)||!Array.isArray(d.labels))throw Error('평가 응답이 현재 예측과 일치하지 않습니다.');
    const labels=new Map(d.labels.map(x=>[String(x.station_id),x.y]));if(labels.size!==stations.length||d.labels.length!==stations.length||stations.some(s=>![0,1].includes(labels.get(s.id))))throw Error('평가 정답 키 불일치');
    for(const s of stations)s.y=labels.get(s.id);evaluation=d;
    byId('eval-content').hidden=false;byId('eval-error').textContent='';byId('eval-note').textContent=day+' 전체 평가 대여소 기준으로 실제 부족 전환 여부와 비교한 결과입니다.';byId('reveal-evaluation').textContent='실제 결과 숨기기';
    const num=x=>Number(x).toLocaleString('ko-KR');
    byId('eval-top').textContent=`${d.top_hits} / ${d.top_count}곳`;byId('eval-top-pct').textContent=pct(d.Top50_Precision);
    byId('eval-positive').textContent=num(d.actual_positives)+'곳';byId('eval-ap').textContent=fmt(d['PR-AUC'],4);byId('eval-f1').textContent=fmt(d.F1,4);
    for(const k of ['TP','FP','FN','TN'])byId('eval-'+k.toLowerCase()).textContent=num(d[k]);
    byId('eval-rates').textContent=`정밀도 ${pct(d.Precision)} · 재현율 ${pct(d.Recall)}`;
    byId('eval-caption').textContent=`상위 ${d.top_count}곳 중 ${d.top_hits}곳에서 실제 부족 전환이 발생했습니다. 전체 실제 부족 대여소 중 추천에 포함된 비율: ${pct(d.Top50_Recall)}.`;
    byId('eval-hit-bar').style.width=(100*(d.Top50_Precision||0))+'%';
    fillTable('daily-top-table',['순위','대여소','위험 점수','예측 분류','실제 결과'],stations.slice(0,d.top_count).map(s=>[s.rank,s.name,fmt(s.score),s.prediction?'부족':'미발생',s.y?'부족':'미발생']));
    renderCustomEvaluation();
    setStage('03 · 평가 완료','예측 점수는 변경하지 않고 실제 결과만 비교');
  }catch(e){if(req===requestNumber)byId('eval-error').textContent='평가 불가: '+e.message;}
  finally{if(req===requestNumber){evaluationLoading=false;render();}}
}
function topStats(rows,k,total){const n=Math.min(k,rows.length),hits=rows.slice(0,n).reduce((a,s)=>a+s.y,0);return {n,hits,p:n?hits/n:null,r:total?hits/total:null};}
function renderCustomEvaluation(){
  if(!evaluation)return;
  const d=evaluation, f=topStats(stations,topK,d.actual_positives), b=d.baseline;
  const map=new Map(stations.map(s=>[s.id,s]));
  const base=b&&Array.isArray(b.order)&&b.order.length===stations.length&&new Set(b.order.map(String)).size===stations.length&&b.order.every(id=>map.has(String(id)))?b.order.map(id=>map.get(String(id))):null;
  const bk=base?topStats(base,topK,d.actual_positives):null,b50=base?topStats(base,50,d.actual_positives):null;
  byId('custom-title').textContent=`사용자 지정 Top-${topK} 평가`;
  byId('custom-hits').textContent=`${f.hits} / ${f.n}곳`;
  byId('custom-precision').textContent=pct(f.p);byId('custom-recall').textContent=pct(f.r);
  byId('custom-lift').textContent=bk&&f.p!==null&&bk.p!==null?`${(f.p-bk.p>=0?'+':'')+fmt((f.p-bk.p)*100,1)}%p`:'—';
  byId('custom-note').textContent=`선택한 ${topK}곳 중 평가 가능한 ${f.n}곳 기준. 공식 Top50과 전체 분류 지표는 변경되지 않습니다. 검색·자치구 필터는 서울 전체 평가 수치를 변경하지 않습니다.`;
  byId('custom-table-title').textContent=`사용자 지정 상위 ${f.n}곳 예측과 실제 결과`;
  fillTable('custom-top-table',['서울 순위','대여소명','번호','위험 점수','실제 결과'],stations.slice(0,f.n).map(s=>[s.rank,s.name,s.id,fmt(s.score),s.y?'부족':'미발생']));
  if(!base){byId('baseline-table').replaceChildren();byId('baseline-note').textContent='공식 B0 비교 자료가 없습니다. 임의 점수로 대체하지 않습니다.';return;}
  const diff=(a,b,isPct)=>Number.isFinite(a)&&Number.isFinite(b)?`${a-b>=0?'+':''}${fmt((a-b)*(isPct?100:1),isPct?1:4)}${isPct?'%p':''}`:'—';
  const line=(name,a,b,p)=>[name,p?pct(a):fmt(a,4),p?pct(b):fmt(b,4),diff(a,b,p)];
  fillTable('baseline-table',['지표','F LightGBM','B0 과거 부족 빈도','F − B0'],[
    line('PR-AUC',d['PR-AUC'],b['PR-AUC'],false),line('F1',d.F1,b.F1,false),line('정밀도',d.Precision,b.Precision,true),line('재현율',d.Recall,b.Recall,true),
    [`공식 Top50 적중`,`${d.top_hits}/${d.top_count}곳`,`${b50.hits}/${b50.n}곳`,`${d.top_hits-b50.hits>=0?'+':''}${d.top_hits-b50.hits}곳`],
    line('공식 Top50 Precision',d.Top50_Precision,b50.p,true),line('공식 Top50 Recall',d.Top50_Recall,b50.r,true),
    [`사용자 Top${topK} 적중`,`${f.hits}/${f.n}곳`,`${bk.hits}/${bk.n}곳`,`${f.hits-bk.hits>=0?'+':''}${f.hits-bk.hits}곳`],
    line(`사용자 Top${topK} Precision`,f.p,bk.p,true),line(`사용자 Top${topK} Recall`,f.r,bk.r,true)]);
  byId('baseline-note').textContent=`동일 날짜·동일 평가 대여소 ${stations.length.toLocaleString()}곳 · F와 B0의 분류 임계값은 각각 2024년 검증에서 고정. 음수 차이는 F가 낮았다는 의미입니다.`;
}
function setTopK(value){const n=Number(value);if(!Number.isInteger(n)||n<1||n>2934){byId('k-note').textContent='1~2,934 사이의 정수를 입력하세요.';return;}topK=n;byId('top-k').value=String(n);byId('k-note').textContent=payload?`요청 ${n}곳 · 실제 추천 ${effectiveK()}곳 · 기존 수동 후보는 유지됩니다.`:'추천 수를 변경해도 모델 점수와 분류 임계값은 변하지 않습니다.';for(const s of stations)s.status=s.rank<=topK?'low':s.prediction===1?'mid':'high';visibleLimit=PAGE_SIZE;results.scrollTop=0;render();renderCustomEvaluation();}
byId('apply-k').onclick=()=>setTopK(byId('top-k').value);
byId('top-k').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();setTopK(e.target.value)}});
for(const b of byId('k-presets').querySelectorAll('button'))b.onclick=()=>setTopK(b.dataset.k);
async function toggleResearch(){
  if(researchOpen){setResearch(false);return;}
  setResearch(true);byId('research-error').textContent='';
  if(!researchLoaded){try{const data=await readJSON('api/research');showMetrics(data);researchLoaded=true;}catch(e){byId('research-error').textContent='연구 결과를 읽지 못했습니다: '+e.message;setResearch(false);return;}}
  setResearch(researchOpen);
}
function drawBoundary(left, top, width, height, markers) {
  if (!boundary) return;
  const scale = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * scale);
  const pixelHeight = Math.round(height * scale);
  if (boundaryCanvas.width !== pixelWidth || boundaryCanvas.height !== pixelHeight) {
    boundaryCanvas.width = pixelWidth;
    boundaryCanvas.height = pixelHeight;
  }
  const ctx = boundaryCanvas.getContext('2d');
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  function trace(rings) {
    for (const ring of rings) {
      ring.forEach(([lon, lat], index) => {
        const p = project(lat, lon);
        if (index === 0) ctx.moveTo(p.x - left, p.y - top);
        else ctx.lineTo(p.x - left, p.y - top);
      });
      ctx.closePath();
    }
  }
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  trace(boundary.outline);
  const satellite = mapMode === 'satellite';
  ctx.fillStyle = satellite ? 'rgba(12, 28, 22, .70)' : 'rgba(228, 236, 231, .88)';
  ctx.fill('evenodd');

  ctx.beginPath();
  trace(boundary.districts);
  ctx.strokeStyle = satellite ? 'rgba(240, 248, 235, .48)' : 'rgba(39, 111, 79, .32)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.beginPath();
  trace(boundary.outline);
  ctx.strokeStyle = satellite ? '#c1edc5' : '#397357';
  ctx.lineWidth = 1.8;
  ctx.stroke();
  const labels = [];
  ctx.font = '700 12px "Noto Sans KR", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3;
  ctx.fillStyle = satellite ? '#fff' : '#193e31';
  ctx.strokeStyle = satellite ? '#162820' : '#fff';
  for (const [name, lon, lat] of boundary.labels ?? []) {
    const p = project(lat, lon);
    const x = p.x - left;
    const y = p.y - top;
    const half = ctx.measureText(name).width / 2 + 3;
    if (x - half < 2 || x + half > width - 2 || y < 10 || y > height - 10) continue;
    for (const dy of [0, -16, 16, -28, 28]) {
      const labelY = y + dy;
      if (labelY < 9 || labelY > height - 10) continue;
      if (labels.some(label => Math.abs(label.x - x) < half + label.half && Math.abs(label.y - labelY) < 15)) continue;
      if (markers.some(marker => Math.abs(marker.x - x) < half + 17 && Math.abs(marker.y - labelY) < 21)) continue;
      ctx.strokeText(name, x, labelY);
      ctx.fillText(name, x, labelY);
      labels.push({x, y: labelY, half});
      break;
    }
  }
}

function drawMap(shown = shownStations()) {
  const width = map.clientWidth;
  const height = map.clientHeight;
  const left = Math.round(center.x - width / 2);
  const top = Math.round(center.y - height / 2);
  const keep = new Set();
  const tileZoom = Math.round(zoom);
  const tileSize = 256 * 2 ** (zoom - tileZoom);
  if(mapMode!=='outline') for (let x = Math.floor(left / tileSize); x <= Math.floor((left + width) / tileSize); x++) {
    for (let y = Math.floor(top / tileSize); y <= Math.floor((top + height) / tileSize); y++) {
      const key = [tileZoom, x, y].join('-');
      keep.add(key);
      let tile = tiles.querySelector('[data-key="' + key + '"]');
      if (!tile) {
        tile = document.createElement('img');
        tile.alt = '';
        tile.draggable = false;
        tile.dataset.key = key;
        if (mapMode === 'satellite') {
          tile.addEventListener('error', () => {
            if (tile.isConnected && mapMode === 'satellite') {
              tile.style.visibility='hidden'; byId('map-message').textContent = '위성지도 연결 실패 · 서울 경계와 대여소는 계속 표시됩니다. 일반지도를 선택할 수 있습니다.';
            }
          }, {once: true});
          tile.src = 'imagery/' + tileZoom + '/' + y + '/' + x + '.jpg';
        } else {
          tile.addEventListener('error', () => {
            if(tile.isConnected && mapMode==='street'){tile.style.visibility='hidden';byId('map-message').textContent='일반지도 연결 실패 · 서울 경계와 대여소는 계속 표시됩니다.';}
          }, {once: true});
          tile.referrerPolicy='strict-origin-when-cross-origin';
          const url=window.STREET_TILE_URL || 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
          tile.src=url.replace('{z}',tileZoom).replace('{x}',x).replace('{y}',y);
        }
        tiles.append(tile);
      }
      tile.style.width = Math.ceil(tileSize) + 'px';
      tile.style.height = Math.ceil(tileSize) + 'px';
      tile.style.left = Math.round(x * tileSize - left) + 'px';
      tile.style.top = Math.round(y * tileSize - top) + 'px';
    }
  }
  [...tiles.children].filter(tile => !keep.has(tile.dataset.key)).forEach(tile => tile.remove());

  const selected = shown.find(station => station.id === selectedId);
  const severity = {low: 0, mid: 1, high: 2, unknown: 3};
  const ordered = shown.filter(station => station.id !== selectedId)
    .sort((first, second) => severity[first.status] - severity[second.status] || first.rank - second.rank);
  if (selected) ordered.unshift(selected);
  const markers = [];
  const placed = new Map();
  const spacing = 34;
  for (const station of ordered) {
    if (!hasCoordinates(station)) continue;
    const position = project(station.lat, station.lon);
    const x = position.x - left;
    const y = position.y - top;
    if (x < 14 || x > width - 14 || y < 14 || y > height - 15) continue;
    const gx = Math.floor(x / spacing);
    const gy = Math.floor(y / spacing);
    let nearby;
    let nearestDistance = spacing;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const point = placed.get((gx + dx) + ':' + (gy + dy));
        if (!point) continue;
        const distance = Math.hypot(x - point.x, y - point.y);
        if (distance < nearestDistance) {
          nearby = point;
          nearestDistance = distance;
        }
      }
    }
    if (nearby) nearby.stations.push(station);
    else placed.set(gx + ':' + gy, {x, y, stations: [station]});
  }
  for (const {x, y, stations: group} of placed.values()) {
    const station = group[0];
    const clustered = group.length > 1;
    const label = clustered ? group.length + '곳' :
      station.score.toFixed(2);
    const pin = makeButton(label, () => {
      if (!clustered) {
        selectStation(station, true);
      } else if (zoom < MAX_ZOOM) {
        center = project(station.lat, station.lon);
        changeZoom(1);
      } else {
        const choices = [...group].sort((a, b) => String(a.id).localeCompare(String(b.id),'ko',{numeric:true}));
        const current = choices.findIndex(item => item.id === selectedId);
        selectStation(choices[(current + 1) % choices.length], false);
      }
    });
    pin.className = 'pin ' + station.status;
    pin.dataset.id = station.id;
    if (clustered) {
      pin.classList.add('cluster');
      pin.dataset.count = group.length;
    }
    pin.style.left = x + 'px';
    pin.style.top = y + 'px';
    pin.title = clustered ? group.length + '개 대여소 · ' + (zoom < MAX_ZOOM ? '눌러서 확대' : '눌러서 대여소 선택') :
      station.name + ' · ' + statusLabel(station) + ' · 위험 점수 ' + station.score.toFixed(3);
    if (clustered && station.id === selectedId) pin.title += ' · 선택 ' + station.name;
    pin.setAttribute('aria-label', pin.title);
    pin.setAttribute('aria-pressed', station.id === selectedId);
    markers.push(pin);
  }
  pins.replaceChildren(...markers);
  drawBoundary(left, top, width, height, [...placed.values()]);
  byId('plus').disabled = zoom >= MAX_ZOOM;
  byId('minus').disabled = zoom <= overviewZoom;
}

function setMapMode(mode, message = '') {
  mapMode = mode;
  const satellite = mode === 'satellite';
  byId('outline').setAttribute('aria-pressed', mode==='outline');
  byId('satellite').setAttribute('aria-pressed', satellite);
  byId('street').setAttribute('aria-pressed', mode==='street');
  byId('satellite-credit').hidden = !satellite;
  byId('street-credit').hidden = mode!=='street';
  byId('map-message').textContent = message;
  tiles.replaceChildren();
  drawMap();
}

byId('outline').addEventListener('click', () => setMapMode('outline'));
byId('satellite').addEventListener('click', () => setMapMode('satellite'));
byId('street').addEventListener('click', () => setMapMode('street'));

function changeZoom(by, x = 0, y = 0) {
  const next = Math.max(overviewZoom, Math.min(MAX_ZOOM, zoom + by));
  if (next === zoom) return;
  const scale = 2 ** (next - zoom);
  zoom = next;
  center = limitToSeoul({x: (center.x + x) * scale - x, y: (center.y + y) * scale - y});
  drawMap();
}

let lastWheelZoom = -Infinity;
map.addEventListener('wheel', event => {
  if (event.ctrlKey || event.deltaY === 0) return;
  event.preventDefault();
  if (event.timeStamp - lastWheelZoom < 120) return;
  lastWheelZoom = event.timeStamp;
  const bounds = map.getBoundingClientRect();
  changeZoom(
    event.deltaY < 0 ? 1 : -1,
    event.clientX - bounds.left - map.clientWidth / 2,
    event.clientY - bounds.top - map.clientHeight / 2
  );
}, {passive: false});

function resetMap() {
  if(map.clientWidth<60||map.clientHeight<60)return;
  zoom=10;
  const nw = project(...SEOUL_NORTHWEST);
  const se = project(...SEOUL_SOUTHEAST);
  const fit = Math.min(
    (map.clientWidth - 36) / (se.x - nw.x),
    (map.clientHeight - 36) / (se.y - nw.y)
  );
  overviewZoom = Math.max(8, zoom + Math.log2(fit));
  zoom = overviewZoom;
  center = seoulCenter();
  drawMap();
}

byId('plus').addEventListener('click', () => changeZoom(1));
byId('minus').addEventListener('click', () => changeZoom(-1));
byId('reset').addEventListener('click', resetMap);

function updateSearch(){visibleLimit=PAGE_SIZE;results.scrollTop=0;render()}
byId('query').addEventListener('input',updateSearch);byId('district').addEventListener('change',()=>{updateSearch();resetMap()});byId('export').addEventListener('click',exportPlan);byId('plan-toggle').addEventListener('click',()=>{if(selectedId!==null)changePlan(selectedId)});
byId('refresh').onclick=async()=>{try{metadata=await readJSON('api/index');selectDate(day||dateInput.value);}catch(e){byId('date-message').textContent=e.message;}};
byId('run-prediction').onclick=runPrediction;byId('reveal-evaluation').onclick=revealEvaluation;byId('go-evaluation').onclick=()=>{byId('evaluation-panel').scrollIntoView({behavior:'smooth',block:'start'});if(!evaluation)revealEvaluation();};byId('toggle-research').onclick=toggleResearch;
dateInput.onchange=()=>selectDate(dateInput.value);

for(const [id,delta] of [['previous',-1],['next',1]])byId(id).onclick=()=>{if(!day)return;const d=new Date(day+'T00:00:00Z');d.setUTCDate(d.getUTCDate()+delta);const v=d.toISOString().slice(0,10);if(v.startsWith('2025-'))selectDate(v)};
let drag = null;
map.addEventListener('pointerdown', event => {
  if (event.button !== 0 || event.target.closest('button, a')) return;
  map.setPointerCapture(event.pointerId);
  drag = {x: event.clientX, y: event.clientY, center};
  map.classList.add('dragging');
});
map.addEventListener('pointermove', event => {
  if (!drag) return;
  center = limitToSeoul({
    x: drag.center.x + drag.x - event.clientX,
    y: drag.center.y + drag.y - event.clientY
  });
  drawMap();
});
map.addEventListener('lostpointercapture', () => {
  drag = null;
  map.classList.remove('dragging');
});

new ResizeObserver(() => {
  const size = map.clientWidth + 'x' + map.clientHeight;
  if (viewportSize !== size) {
    viewportSize = size;
    resetMap();
  } else {
    drawMap();
  }
}).observe(map);


function fillTable(id,headers,rows,choose){const table=byId(id);table.replaceChildren();const h=table.createTHead().insertRow();for(const x of headers){const c=document.createElement('th');c.textContent=x;h.append(c)}const body=table.createTBody();for(const values of rows){const row=body.insertRow();if(choose&&choose(values))row.className='selected-model';for(const val of values)row.insertCell().textContent=val;}}
function showMetrics(r){byId('metric-cards').replaceChildren();byId('importance').replaceChildren();fillTable('metrics',['모델','2024 검증 AP','2025 평가 AP','2025 F1','Top50 Precision','Top50 Recall','임계값'],r.metrics.map(m=>[m['모델'],fmt(m['검증_PR-AUC'],4),fmt(m['PR-AUC'],4),fmt(m.F1,4),pct(m.Top50_Precision),pct(m.Top50_Recall),fmt(m['임계값'],2)]),x=>x[0]==='F LightGBM');
 const f=r.metrics.find(x=>x['모델']==='F LightGBM');byId('model-selection').textContent='최종 모델 F LightGBM · 15개 입력 변수 · 검증 AP 최고 · 공식 평가 994,511행';
 for(const [label,value] of [['검증 AP',fmt(f['검증_PR-AUC'],4)],['평가 AP',fmt(f['PR-AUC'],4)],['F1',fmt(f.F1,4)],['Top50 정밀도',pct(f.Top50_Precision)]]){const e=document.createElement('div'),l=document.createElement('small'),v=document.createElement('strong');l.textContent=label;v.textContent=value;e.append(l,v);byId('metric-cards').append(e)}
 fillTable('priority-record',['순위','대여소 번호','공식 위험 점수','실제 부족 전환'],r.priority.map(x=>[x.rank,x.station_id,fmt(x.score),x.y?'발생':'미발생']));
 for(const x of r.importance){const e=document.createElement('div');e.className='importance-row';const l=document.createElement('span'),track=document.createElement('div'),bar=document.createElement('i'),v=document.createElement('b');l.textContent=x.label;track.className='importance-track';bar.style.width=(x.share*100)+'%';track.append(bar);v.textContent=(x.share*100).toFixed(2)+'%';e.append(l,track,v);byId('importance').append(e)}
 byId('audit-note').textContent='공식 기준 커밋 '+r.reference_commit+'. 날짜별 F 재추론은 공식 pred_test.parquet와 점수(허용오차 1e-10) 및 정답·분류를 비교한 뒤 표시합니다. 입력 파일 미연결 상태에서는 성능표와 공식 기록만 표시합니다.';
 byId('model-note').textContent='F LightGBM · 15개 입력 변수 · 분류 임계값 0.65 · 실제 부족 여부는 평가용으로만 사용. 2025년 재현, 전날 18시 시점 가정.';
}
async function initialize(){try{metadata=await readJSON('api/index');if(metadata.app_id!=='ddareungi-f-replay-v4')throw Error('F 전용 v4 서버가 아닙니다. RUN_F_REPLAY.py 실행 후 터미널에 표시되는 새 주소로 접속하세요.');for(const gu of metadata.districts)byId('district').append(new Option(gu,gu));selectDate(dateInput.value||'2025-07-16')}catch(e){byId('date-message').textContent='RUN_F_REPLAY.py를 실행한 뒤 터미널에 표시된 F 전용 주소를 여세요: '+e.message;byId('date-message').classList.add('missing')}}
initialize();readJSON('seoul-boundary.json').then(x=>{boundary=x;drawMap()}).catch(()=>{});
