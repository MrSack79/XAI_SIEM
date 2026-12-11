import matplotlib.pyplot as plt, numpy as np, matplotlib.ticker as mt
llm=["Llama‑3.1‑8B","Mistral‑7B","Qwen2.5‑7B"]
eq=[np.mean([14.67,16.13,16.36]),np.mean([-0.70,0.79,-0.60]),np.mean([10.76,12.30,12.38])]
ori=[np.mean([15.73,17.80,18.01]),np.mean([4.85,7.03,6.68]),np.mean([9.04,11.11,11.09])]
post=[np.mean([20.38,21.77,23.14]),np.mean([12.00,17.14,15.10]),np.mean([13.56,15.40,16.30])]
x=np.arange(3); w=0.26
fig,ax=plt.subplots(figsize=(6.8,3.8))
for k,(v,l,c) in enumerate([(eq,"Pretest (misma información factual)","#9aa3ad"),(ori,"Pretest sin técnica MITRE (1.ª versión)","#d9dde2"),(post,"Postest (con explicación)","#1f4e79")]):
    b=ax.bar(x+(k-1)*w,v,w,label=l,color=c,edgecolor="black",lw=.5)
    for xi,vi in zip(x+(k-1)*w,v): ax.text(xi,vi+(0.4 if vi>=0 else -1.4),f"{vi:.1f}".replace(".",","),ha="center",fontsize=7.5)
ax.axhline(0,color="black",lw=.6); ax.axhline(50,color="#c53030",lw=.8,ls=":")
ax.text(2.45,48,"nivel Medio (50 %)",color="#c53030",fontsize=7.5,ha="right",va="top")
ax.set_xticks(x); ax.set_xticklabels(llm); ax.set_ylabel("BERTScore F1 reescalado (%)"); ax.set_ylim(-3,52)
ax.legend(fontsize=7.5,loc="upper right",bbox_to_anchor=(1,0.9)); ax.grid(axis="y",alpha=.3,lw=.4)
plt.tight_layout(); plt.savefig("D3_bertscore_v17.png",dpi=200)
