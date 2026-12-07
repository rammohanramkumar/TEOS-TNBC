import numpy as np
from scipy import stats
d={"GSE31519":(1.18,0.70,1.97,"EFS",62,23,"untreated/mixed"),"GSE58812":(1.75,1.13,2.72,"MFS",107,31,""),
"GSE25066":(1.12,0.87,1.44,"DRFS",178,64,"neoadjuvant"),"GSE21653":(1.40,0.91,2.17,"DFS",84,26,""),
"METABRIC":(0.96,0.77,1.19,"RFS",293,121,""),"TCGA":(0.78,0.51,1.19,"DFS",134,21,"")}
def dl(keys):
    y=np.array([np.log(d[k][0]) for k in keys]); se=np.array([(np.log(d[k][2])-np.log(d[k][1]))/(2*1.959964) for k in keys])
    w=1/se**2; yf=(w*y).sum()/w.sum(); Q=(w*(y-yf)**2).sum(); df=len(y)-1
    C=w.sum()-(w**2).sum()/w.sum(); t2=max(0,(Q-df)/C); ws=1/(se**2+t2); yr=(ws*y).sum()/ws.sum(); ser=np.sqrt(1/ws.sum())
    I2=max(0,(Q-df)/Q) if Q>0 else 0; p=2*(1-stats.norm.cdf(abs(yr/ser))); pQ=1-stats.chi2.cdf(Q,df)
    n=sum(d[k][4] for k in keys); ev=sum(d[k][5] for k in keys)
    return f"k={len(keys)} n={n} events={ev}: HR {np.exp(yr):.2f} (95% CI {np.exp(yr-1.959964*ser):.2f}-{np.exp(yr+1.959964*ser):.2f}), P={p:.2f}, I2={I2:.2f}, tau2={t2:.3f}, Q P={pQ:.2f}"
allk=list(d)
print("All:", dl(allk))
print("Excl GSE25066:", dl([k for k in allk if k!="GSE25066"]))
print("Excl TCGA:", dl([k for k in allk if k!="TCGA"]))
print("Distant-metastasis endpoints (MFS, DRFS):", dl(["GSE58812","GSE25066"]))
print("Recurrence endpoints (RFS, DFS, EFS):", dl(["GSE31519","GSE21653","METABRIC","TCGA"]))
print("Excl GSE58812:", dl([k for k in allk if k!="GSE58812"]))
for k in allk: print("Leave out",k, dl([j for j in allk if j!=k]))
