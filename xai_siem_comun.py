"""Código común del benchmark XAI-SIEM (generado por 02_modelos.ipynb; lo importan los notebooks 02-06).
Contiene el preprocesamiento, las redes neuronales y el envoltorio ModeloSIEM. No editar a mano."""
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.metrics import f1_score

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

def fijar_semillas(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def log_signo(a):
    return np.sign(a) * np.log1p(np.abs(a))

class Preprocesador:
    def __init__(self, modo, cat, num, semilla, min_frec=20):
        self.modo, self.cat, self.num, self.semilla, self.min_frec = modo, list(cat), list(num), semilla, min_frec

    def _frec(self, X):
        return np.column_stack([X[c].astype(str).map(self.frec_[c]).fillna(0.0).to_numpy() for c in self.cat]) \
            if self.cat else np.empty((len(X), 0))

    def fit_transform(self, X, y):
        X = X.reset_index(drop=True)
        if self.modo == "catboost":
            self.columnas_ = self.cat + self.num; self.origen_ = {c: c for c in self.columnas_}
            return self.transform(X)
        if self.modo == "ft":
            self.vocab_ = {}
            for c in self.cat:
                vc = X[c].astype(str).value_counts()
                self.vocab_[c] = {v: i + 1 for i, v in enumerate(vc[vc >= self.min_frec].index)}  # 0 = otra
            self.cards_ = [len(self.vocab_[c]) + 1 for c in self.cat]
            self.esc_ = StandardScaler().fit(log_signo(X[self.num].to_numpy(dtype="float64")))
            self.columnas_ = self.num + self.cat; self.origen_ = {c: c for c in self.columnas_}
            return self.transform(X)
        # modos 'arbol' y 'red'
        self.frec_ = {c: X[c].astype(str).value_counts(normalize=True).to_dict() for c in self.cat}
        cols, origen = [], {}
        for c in self.cat:
            cols.append(f"{c}__frec"); origen[f"{c}__frec"] = c
        if self.cat:
            self.te_ = TargetEncoder(target_type="multiclass", cv=5, shuffle=True, random_state=self.semilla)
            te_tr = self.te_.fit_transform(X[self.cat].astype(str), y)       # validación cruzada interna: sin fuga
            for nombre in self.te_.get_feature_names_out():
                origen[nombre] = next(c for c in self.cat if nombre.startswith(c + "_"))
            cols += list(self.te_.get_feature_names_out())
        else:
            te_tr = np.empty((len(X), 0))
        cols += self.num; origen.update({c: c for c in self.num})
        M = np.column_stack([self._frec(X), te_tr, X[self.num].to_numpy(dtype="float64")])
        if self.modo == "red":
            self.esc_ = StandardScaler().fit(log_signo(M))
            M = self.esc_.transform(log_signo(M))
        self.columnas_, self.origen_ = cols, origen
        return M.astype("float32")

    def transform(self, X):
        X = X.reset_index(drop=True)
        if self.modo == "catboost":
            Z = X[self.columnas_].copy()
            for c in self.cat:
                Z[c] = Z[c].astype(str)
            return Z
        if self.modo == "ft":
            xn = self.esc_.transform(log_signo(X[self.num].to_numpy(dtype="float64"))).astype("float32")
            xc = np.column_stack([X[c].astype(str).map(self.vocab_[c]).fillna(0).to_numpy(dtype="int64")
                                  for c in self.cat]) if self.cat else np.zeros((len(X), 0), dtype="int64")
            return (xn, xc)
        te = self.te_.transform(X[self.cat].astype(str)) if self.cat else np.empty((len(X), 0))
        M = np.column_stack([self._frec(X), te, X[self.num].to_numpy(dtype="float64")])
        if self.modo == "red":
            M = self.esc_.transform(log_signo(M))
        return M.astype("float32")

def pesos_clase(y, K, exp):
    n = np.bincount(y, minlength=K).astype(float); n[n == 0] = 1
    w = (len(y) / (K * n)) ** exp
    w = w / (w[y].mean())               # media 1 sobre las muestras
    return w

class MLP(nn.Module):
    def __init__(self, n_in, n_out, capas=2, ancho=256, drop=0.2):
        super().__init__()
        bloques, d = [], n_in
        for _ in range(capas):
            bloques += [nn.Linear(d, ancho), nn.ReLU(), nn.Dropout(drop)]; d = ancho
        self.red = nn.Sequential(*bloques, nn.Linear(d, n_out))
    def forward(self, xn, xc=None):
        return self.red(xn)

class CNNLSTM(nn.Module):
    def __init__(self, n_in, n_out, canales=64, oculto=64, drop=0.2):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, canales, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(canales),
                                  nn.MaxPool1d(2))
        self.lstm = nn.LSTM(canales, oculto, batch_first=True)
        self.cabeza = nn.Sequential(nn.Dropout(drop), nn.Linear(oculto, n_out))
    def forward(self, xn, xc=None):
        h = self.conv(xn.unsqueeze(1)).transpose(1, 2)       # (B, L/2, canales)
        _, (hn, _) = self.lstm(h)
        return self.cabeza(hn[-1])

class FTTransformer(nn.Module):
    def __init__(self, n_num, cards, n_out, d_token=64, capas=2, cabezas=8, drop=0.1):
        super().__init__()
        self.w_num = nn.Parameter(torch.randn(n_num, d_token) * 0.02)
        self.b_num = nn.Parameter(torch.zeros(n_num, d_token))
        self.embs = nn.ModuleList([nn.Embedding(c, d_token) for c in cards])
        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
        capa = nn.TransformerEncoderLayer(d_token, cabezas, dim_feedforward=2 * d_token, dropout=drop,
                                          activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(capa, capas, enable_nested_tensor=False)
        self.cabeza = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, n_out))
    def forward(self, xn, xc):
        tok = xn.unsqueeze(-1) * self.w_num + self.b_num
        if len(self.embs):
            tok = torch.cat([tok, torch.stack([e(xc[:, i]) for i, e in enumerate(self.embs)], 1)], 1)
        tok = torch.cat([self.cls.expand(len(tok), -1, -1), tok], 1)
        return self.cabeza(self.enc(tok)[:, 0])

def _a_tensores(Z):
    if isinstance(Z, tuple):
        return torch.as_tensor(Z[0]), torch.as_tensor(Z[1])
    return torch.as_tensor(Z), torch.zeros((len(Z), 0), dtype=torch.long)

@torch.no_grad()
def predecir_red(red, Z, lote=8192):
    red.eval(); xn, xc = _a_tensores(Z); out = []
    for i in range(0, len(xn), lote):
        with torch.autocast(device_type="cuda", enabled=DISPOSITIVO == "cuda"):
            out.append(torch.softmax(red(xn[i:i+lote].to(DISPOSITIVO), xc[i:i+lote].to(DISPOSITIVO)).float(), 1).cpu())
    return torch.cat(out).numpy()

def entrenar_red(red, Ztr, ytr, Zva, yva, w_clase, lr, wd, epocas, lote, semilla, paciencia=3):
    fijar_semillas(semilla)
    red = red.to(DISPOSITIVO)
    opt = torch.optim.AdamW(red.parameters(), lr=lr, weight_decay=wd)
    perdida = nn.CrossEntropyLoss(weight=torch.as_tensor(w_clase, dtype=torch.float32, device=DISPOSITIVO))
    escalador = torch.amp.GradScaler("cuda", enabled=DISPOSITIVO == "cuda")
    xn, xc = _a_tensores(Ztr); yt = torch.as_tensor(ytr, dtype=torch.long)
    g = torch.Generator().manual_seed(semilla)
    mejor, estado, sin_mejora, hist = -1.0, None, 0, []
    for ep in range(epocas):
        red.train(); perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), lote):
            b = perm[i:i+lote]
            with torch.autocast(device_type="cuda", enabled=DISPOSITIVO == "cuda"):
                l = perdida(red(xn[b].to(DISPOSITIVO), xc[b].to(DISPOSITIVO)), yt[b].to(DISPOSITIVO))
            opt.zero_grad(set_to_none=True); escalador.scale(l).backward(); escalador.step(opt); escalador.update()
        f1 = f1_score(yva, predecir_red(red, Zva).argmax(1), average="macro")
        hist.append(f1)
        if f1 > mejor + 1e-4:
            mejor, sin_mejora = f1, 0
            estado = {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    red.load_state_dict(estado)
    return red.cpu(), hist

class ModeloSIEM:
    # Envoltorio común: preprocesamiento + estimador. predict_proba(X_crudo) con la tabla del notebook 01.
    def __init__(self, nombre, prep, est, familia, clases, atributos, categoricas, neg, base=None):
        self.nombre, self.prep, self.est, self.familia, self.base = nombre, prep, est, familia, base
        self.clases, self.atributos, self.categoricas, self.neg, self.tau = list(clases), list(atributos), list(categoricas), neg, None

    def transformar(self, X):
        return self.prep.transform(X[self.atributos]) if self.prep is not None else X[self.atributos]

    def predict_proba(self, X):
        if self.familia == "apilamiento":
            return self.est.predict_proba(np.column_stack([m.predict_proba(X) for m in self.base]))
        Z = self.transformar(X)
        if self.familia == "red":
            self.est.to(DISPOSITIVO); return predecir_red(self.est, Z)
        if self.familia == "catboost":
            import catboost as cb
            return self.est.predict_proba(cb.Pool(Z, cat_features=self.prep.cat))
        return self.est.predict_proba(Z)

    def predecir(self, X, calibrado=True):
        P = self.predict_proba(X)
        return decidir(P, self.tau if calibrado else None, self.neg), P

def decidir(P, tau, neg):
    # Regla de decisión: argmax; con τ, la clase negativa solo se asigna si P(neg) ≥ τ.
    if tau is None:
        return P.argmax(1)
    Q = P.copy(); Q[:, neg] = -1
    return np.where(P[:, neg] >= tau, neg, Q.argmax(1))
