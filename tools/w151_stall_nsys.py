from pathlib import Path
import sqlite3,json
out={}
for name in ['pre','post']:
    path=Path('../reports')/(name+'-151-on-single-nsys')/'capture.sqlite'
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    api=" from DX12_API a join StringIds s on a.nameId=s.id "
    groups=db.execute("select globalTid,count(*),min(start),max(start)"+api+
        "where s.value like '%ExecuteCommandLists%' group by globalTid").fetchall()
    [(tid,n,b,e)]=[r for r in groups if r[1]==17]
    d=dict(thread=tid,submissions=n,firstToLastMs=(e-b)/1e6)
    rows=db.execute("select s.value,count(*),round(sum(a.end-a.start)/1e6,5)"+api+
                    "where a.globalTid=? group by a.nameId",(tid,))
    d['worker']={key:[count,ms] for key,count,ms in rows if any(
        x in key for x in ('Create','Copy','Map','Wait','Signal','ExecuteCommandLists'))}
    print(name,d)
    out[name]=d
Path('../reports/nsight.json').write_text(json.dumps(out,indent=2))
