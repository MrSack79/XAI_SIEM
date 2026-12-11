import matplotlib.pyplot as plt, numpy as np
import matplotlib.ticker as mt
K=[1,3,5,10]
d={"XGBoost (TreeSHAP)":{"postest":[.231,.304,.299,.289],"pretest":[.080,.228,.286,.341],"global":[.193,.354,.354,.359],"azar":[.002,.019,.016,.052]},
   "FT-Transformer (GI)":{"postest":[.076,.073,.097,.157],"pretest":[.076,.139,.165,.239],"global":[.107,.274,.300,.359],"azar":[.003,.009,.006,.038]},
   "Apilamiento (KernelSHAP)":{"postest":[.155,.301,.297,.297],"pretest":[.111,.242,.290,.334],"global":[.220,.377,.402,.397],"azar":[.002,.022,.023,.061]}}
lab={"postest":"Postest (motor XAI)","pretest":"Pretest (LIME)","global":"Top global estático","azar":"Azar"}
col={"postest":"#1f4e79","pretest":"#9aa3ad","global":"#c05621","azar":"#cbd5e0"}
mk={"postest":"o","pretest":"s","global":"^","azar":"x"}
fig,axs=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
for ax,(m,v) in zip(axs,d.items()):
    for c in ["postest","pretest","global","azar"]:
        ax.plot(K,v[c],marker=mk[c],color=col[c],label=lab[c])
    ax.set_title(m,fontsize=10); ax.set_xticks(K); ax.set_xlabel("k atributos borrados"); ax.grid(alpha=.3,lw=.4)
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda x,_: f"{x:.1f}".replace(".",",")))
axs[0].set_ylabel("Caída de la probabilidad (Δp)"); axs[0].legend(fontsize=7.5)
plt.tight_layout(); plt.savefig("F9_borrado_local_global.png",dpi=200)
