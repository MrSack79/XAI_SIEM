import matplotlib.pyplot as plt
# (etiqueta, F1 macro GUIDE test media, inferencia ms (Tabla 7), explicación ms (Tabla 13), postest?)
P=[("XGBoost + TreeSHAP",0.758,156.4,261.8,True),
   ("FT-Transformer + GI",0.750,14.3,30.7,True),
   ("Apilamiento + KernelSHAP",0.765,297.2,12555.1,True),
   ("XGBoost + LIME",0.758,156.4,322.0,False),
   ("FT-Transformer + LIME",0.750,14.3,174.5,False),
   ("Apilamiento + LIME",0.765,297.2,2539.4,False)]
fig,ax=plt.subplots(figsize=(6.8,4.2))
for n,f,i,e,post in P:
    t=i+e
    ax.scatter(t,f,s=70,marker="o" if post else "s",color="#1f4e79" if post else "#b0b7c0",edgecolor="black",zorder=3)
    off={"XGBoost + TreeSHAP":(-40,-26),"FT-Transformer + GI":(8,4),"Apilamiento + KernelSHAP":(-75,-26),
         "XGBoost + LIME":(10,4),"FT-Transformer + LIME":(10,-12),"Apilamiento + LIME":(-40,8)}[n]
    ax.annotate(f"{n}\n{t:,.0f} ms".replace(","," "),(t,f),textcoords="offset points",xytext=off,fontsize=7.5)
fr=sorted([(i+e,f) for n,f,i,e,p in P if p])
ax.plot([a for a,b in fr],[b for a,b in fr],"--",color="#1f4e79",lw=1,zorder=2,label="Frontera de Pareto (motor XAI)")
ax.axvline(1000,color="#c53030",lw=0.8,ls=":"); ax.text(1080,0.7465,"referencia: 1 s por alerta",color="#c53030",fontsize=7.5)
ax.set_xscale("log"); ax.set_xlim(25,40000); ax.set_ylim(0.745,0.769)
ax.set_xlabel("Latencia por alerta: inferencia + explicación (ms, escala log)")
ax.set_ylabel("F1 macro de prueba (GUIDE)")
from matplotlib.lines import Line2D
h=[Line2D([],[],marker="o",ls="",color="#1f4e79",mec="black",label="Postest (motor XAI)"),
   Line2D([],[],marker="s",ls="",color="#b0b7c0",mec="black",label="Pretest (LIME)"),
   Line2D([],[],ls="--",color="#1f4e79",label="Frontera de Pareto")]
ax.legend(handles=h,fontsize=7.5,loc="lower right"); ax.grid(alpha=0.3,which="both",lw=0.4)
import matplotlib.ticker as mt
ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v,_: f"{v:.3f}".replace(".",",")))
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,_: f"{v:,.0f}".replace(","," ")))
plt.tight_layout(); plt.savefig("F8_pareto_latencia.png",dpi=200)
for n,f,i,e,p in P: print(n,f,i+e)
