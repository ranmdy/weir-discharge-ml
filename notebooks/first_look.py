# Quick hand check of the thesis numbers before writing src/thesis_case.py. Plain python, no packages.
import math
y0=[.096,.097,.097,.099,.101,.102,.102,.103,.104,.104]
Q=[1.31e-4,1.29e-4,1.38e-4,1.40e-4,1.54e-4,1.63e-4,1.73e-4,1.76e-4,1.87e-4,2.0e-4]
b=0.3
# head implied by critical flow over a broad crest, H = 1.5 yc
for y,q in zip(y0,Q):
    yc=(q/b)**(2/3)/9.81**(1/3); print(f"y0={y*1000:.0f}mm yc={yc*1000:.2f}mm 1.5yc={1.5*yc*1000:.2f}mm")
# free fit Q = C*1.705*b*(y0-P)^1.5 over P grid, C by LS
best=[]
for i in range(0,960):
    P=i*1e-4
    x=[1.705*b*(y-P)**1.5 for y in y0]
    C=sum(a*q for a,q in zip(x,Q))/sum(a*a for a in x)
    sse=sum((q-C*a)**2 for a,q in zip(x,Q))
    best.append((sse,P,C))
best.sort(); print(best[:3])
for P in (0.05,0.07,0.08,0.09,0.092):
    print(P,[round(q/(1.705*b*(y-P)**1.5),3) for y,q in zip(y0,Q)])
