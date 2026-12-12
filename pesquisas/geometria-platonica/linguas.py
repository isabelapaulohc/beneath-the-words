"""Teste pré-registrado 5: a língua molda a geometria? Dias e meses com nomes de contagem × com nomes próprios.

Ver preregistro-linguas.md. Para cada língua e família (dias, meses), cada palavra é medida em 10 frases;
os centroides vão para o plano das direções principais onde mais formam um polígono em ordem
(o mesmo F do pré-registro 4). Nesse plano mede-se G, o maior intervalo entre vizinhas (dando a volta)
dividido pela mediana dos intervalos: perto de 1 num círculo; grande quando a volta se abre em algum ponto.

Uso:
    python linguas.py sintetico
    python linguas.py modelo saida.json
"""
import itertools, json, sys, time
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu

CAMADAS_PRINCIPAIS = [6, 13, 20]
N_PCS = 5
ORDEM_MIN = 0.4
SEMENTE = 20261209

# tipo do nome: "contagem" (o nome é um número ordinal ou cardinal) ou "próprio" (deuses, astros, festas, nomes latinos)
LINGUAS = {
    "es": {"dias": ("próprio", ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]),
           "meses": ("próprio", ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                                 "septiembre", "octubre", "noviembre", "diciembre"])},
    "fr": {"dias": ("próprio", ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]),
           "meses": ("próprio", ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
                                 "septembre", "octobre", "novembre", "décembre"])},
    "de": {"dias": ("próprio", ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]),
           "meses": ("próprio", ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
                                 "September", "Oktober", "November", "Dezember"])},
    "ja": {"dias": ("próprio", ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"]),
           "meses": ("contagem", ["一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月",
                                  "九月", "十月", "十一月", "十二月"])},
    "el": {"dias": ("contagem", ["Δευτέρα", "Τρίτη", "Τετάρτη", "Πέμπτη", "Παρασκευή", "Σάββατο", "Κυριακή"]),
           "meses": ("próprio", ["Ιανουάριος", "Φεβρουάριος", "Μάρτιος", "Απρίλιος", "Μάιος", "Ιούνιος", "Ιούλιος",
                                 "Αύγουστος", "Σεπτέμβριος", "Οκτώβριος", "Νοέμβριος", "Δεκέμβριος"])},
    "he": {"dias": ("contagem", ["יום שני", "יום שלישי", "יום רביעי", "יום חמישי", "יום שישי", "שבת", "יום ראשון"]),
           "meses": ("próprio", ["ינואר", "פברואר", "מרץ", "אפריל", "מאי", "יוני", "יולי", "אוגוסט",
                                 "ספטמבר", "אוקטובר", "נובמבר", "דצמבר"])},
    "ar": {"dias": ("contagem", ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]),
           "meses": ("próprio", ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس",
                                 "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"])},
    "zh": {"dias": ("contagem", ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]),
           "meses": ("contagem", ["一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月",
                                  "九月", "十月", "十一月", "十二月"])},
    # referências: geraram a hipótese, ficam fora da decisão
    "pt": {"dias": ("contagem", ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira",
                                 "sábado", "domingo"]),
           "meses": ("próprio", ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
                                 "setembro", "outubro", "novembro", "dezembro"])},
    "en": {"dias": ("próprio", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
           "meses": ("próprio", ["January", "February", "March", "April", "May", "June", "July", "August",
                                 "September", "October", "November", "December"])},
}
REFERENCIAS = {"pt", "en"}
DIAS_CONTAGEM = ["el", "he", "ar", "zh"]
DIAS_PROPRIO = ["es", "fr", "de", "ja"]

FRASES = {
    "es": ["Piensa en: {}", "La palabra es {}.", "Ella escribió {} en la pizarra.", "Dije {} en voz alta.",
           "En el papel ponía {}.", "La respuesta correcta era {}.", "La tarjeta solo decía {}.",
           "Subraya la palabra {}.", "Anoté {} en la agenda.", "La etiqueta mostraba {}."],
    "fr": ["Pense à : {}", "Le mot est {}.", "Elle a écrit {} au tableau.", "J'ai dit {} à voix haute.",
           "Sur le papier, il était écrit {}.", "La bonne réponse était {}.", "La carte disait seulement {}.",
           "Souligne le mot {}.", "J'ai noté {} dans l'agenda.", "L'étiquette indiquait {}."],
    "de": ["Denk an: {}", "Das Wort ist {}.", "Sie schrieb {} an die Tafel.", "Ich sagte laut {}.",
           "Auf dem Zettel stand {}.", "Die richtige Antwort war {}.", "Auf der Karte stand nur {}.",
           "Unterstreiche das Wort {}.", "Ich notierte {} im Kalender.", "Das Etikett zeigte {}."],
    "ja": ["考えてみて：{}", "その言葉は{}です。", "彼女は黒板に{}と書いた。", "私は{}と声に出して言った。",
           "紙には{}と書いてあった。", "正しい答えは{}だった。", "カードには{}とだけ書いてあった。",
           "{}という言葉に下線を引いて。", "手帳に{}と書き込んだ。", "ラベルには{}と表示されていた。"],
    "el": ["Σκέψου: {}", "Η λέξη είναι {}.", "Έγραψε {} στον πίνακα.", "Είπα {} δυνατά.",
           "Στο χαρτί έγραφε {}.", "Η σωστή απάντηση ήταν {}.", "Η κάρτα έλεγε μόνο {}.",
           "Υπογράμμισε τη λέξη {}.", "Σημείωσα {} στο ημερολόγιο.", "Η ετικέτα έδειχνε {}."],
    "he": ["חשוב על: {}", "המילה היא {}.", "היא כתבה {} על הלוח.", "אמרתי {} בקול.",
           "על הנייר היה כתוב {}.", "התשובה הנכונה הייתה {}.", "על הכרטיס היה כתוב רק {}.",
           "סמן את המילה {}.", "רשמתי {} ביומן.", "על התווית הופיע {}."],
    "ar": ["فكّر في: {}", "الكلمة هي {}.", "كتبت {} على السبورة.", "قلت {} بصوت عالٍ.",
           "كان مكتوبًا على الورقة {}.", "كانت الإجابة الصحيحة {}.", "كانت البطاقة تقول فقط {}.",
           "ضع خطًا تحت كلمة {}.", "دوّنت {} في المفكرة.", "كانت اللافتة تُظهر {}."],
    "zh": ["想一想：{}", "这个词是{}。", "她在黑板上写了{}。", "我大声说了{}。", "纸上写着{}。",
           "正确答案是{}。", "卡片上只写着{}。", "请在{}这个词下面画线。", "我在日程本上记下了{}。", "标签上显示的是{}。"],
    "pt": ["Pense em: {}", "A palavra é {}.", "Ela escreveu {} no quadro.", "Eu disse {} em voz alta.",
           "No papel estava escrito {}.", "A resposta certa era {}.", "O cartão dizia apenas {}.",
           "Sublinhe a palavra {}.", "Escrevi {} na agenda.", "A etiqueta mostrava {}."],
    "en": ["Think of: {}", "The word is {}.", "She wrote {} on the board.", "I said {} out loud.",
           "The paper said {}.", "The right answer was {}.", "The card only said {}.",
           "Underline the word {}.", "I wrote {} in my planner.", "The label showed {}."],
}


# ---------------------------------------------------------------- medidas

def medidas(C):
    """C: centroides (k × d) na ordem do mundo.
    F: maior fração de Fourier (polígono em ordem) entre os planos de duas das N_PCS direções principais.
    G: no plano de maior F, o maior intervalo entre vizinhas (com a volta) / mediana dos intervalos.
    onde: índice da palavra depois da qual fica o maior intervalo.
    ordem: max(ρ circular, ρ linear) das distâncias nas N_PCS direções (o modelo sabe a ordem?)."""
    k = len(C)
    Cc = C - C.mean(0)
    _, _, Vt = np.linalg.svd(Cc, full_matrices=False)
    P = Cc @ Vt[:N_PCS].T
    w = np.exp(-2j * np.pi * np.arange(k) / k)
    melhor = None
    for a, b in itertools.combinations(range(P.shape[1]), 2):
        z = P[:, a] + 1j * P[:, b]
        z = z - z.mean()
        F = max(abs(z @ w) ** 2, abs(z @ w.conj()) ** 2) / (k * (abs(z) ** 2).sum())
        if melhor is None or F > melhor[0]:
            melhor = (F, z, (a + 1, b + 1))
    F, z, plano = melhor
    passos = np.abs(np.roll(z, -1) - z)  # passo i: da palavra i para a i+1 (a última volta para a primeira)
    G = float(passos.max() / np.median(passos))
    i, j = np.triu_indices(k, 1)
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)[i, j]
    lin = np.abs(i - j)
    rc, rl = spearmanr(D, np.minimum(lin, k - lin))[0], spearmanr(D, lin)[0]
    return {"F": round(float(F), 3), "G": round(G, 3), "onde": int(passos.argmax()), "plano": list(plano),
            "ordem": round(float(max(rc, rl)), 3)}


# ---------------------------------------------------------------- validação sintética

def sintetico():
    rng = np.random.default_rng(SEMENTE)
    D, T = 2304, 10

    def gerar(S, ruido_item, ruido_frase=1.0):
        k = len(S)
        Q, _ = np.linalg.qr(rng.normal(size=(D, S.shape[1])))
        item = S @ Q.T + ruido_item * rng.normal(size=(k, D)) / np.sqrt(D)
        return (item[None] + 3 * rng.normal(size=(T, 1, D)) + ruido_frase * rng.normal(size=(T, k, D)) / np.sqrt(D)).mean(0)

    circ = lambda k: np.c_[np.cos(2 * np.pi * np.arange(k) / k), np.sin(2 * np.pi * np.arange(k) / k)]
    reta = lambda k: 2 * np.linspace(-1, 1, k)[:, None]

    def ferradura(k):
        t = np.linspace(0, 1, k)
        Kt = np.exp(-((t[:, None] - t[None]) ** 2) / (2 * 0.15 ** 2))
        v, V = np.linalg.eigh(Kt)
        return 2 * V * np.sqrt(np.clip(v, 0, None))

    print("G (mediana e faixa de 50 repetições) e ordem média; ruído de palavra 1× e 2×")
    res = {}
    for k in (7, 12):
        for nome, S in (("círculo", circ(k)), ("reta", reta(k)), ("ferradura", ferradura(k)), ("ao acaso", np.zeros((k, 1)))):
            for ri in (1.0, 2.0):
                ms = [medidas(gerar(S, ri)) for _ in range(50)]
                g = np.array([m["G"] for m in ms]); o = np.mean([m["ordem"] for m in ms])
                res[(k, nome, ri)] = g
                print(f"  k={k:2d} {nome:10s} ruído {ri}: G mediano {np.median(g):5.2f} [{g.min():5.2f}–{g.max():5.2f}]  ordem {o:+.2f}")
    # o teste de grupo separa 4 círculos de 4 retas? e 4 círculos de 4 círculos (falso positivo)?
    def grupo(a, b, n=200):
        ps = []
        for _ in range(n):
            ga = [np.mean([medidas(gerar(a, 2.0))["G"] for _ in range(3)]) for _ in range(4)]
            gb = [np.mean([medidas(gerar(b, 2.0))["G"] for _ in range(3)]) for _ in range(4)]
            ps.append(mannwhitneyu(ga, gb, alternative="greater", method="exact").pvalue)
        return np.mean(np.array(ps) <= 0.05)
    print(f"\nteste de grupo (4 × 4 línguas, 3 camadas, ruído 2×), fração com p ≤ 0,05:")
    print(f"  retas × círculos (deve detectar):       {grupo(reta(7), circ(7)):.2f}")
    print(f"  ferraduras × círculos (deve detectar):  {grupo(ferradura(7), circ(7)):.2f}")
    print(f"  círculos × círculos (falso positivo):   {grupo(circ(7), circ(7)):.2f}")


# ---------------------------------------------------------------- teste no modelo

def modelo(saida):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tok.padding_side = "right"
    mdl = AutoModel.from_pretrained("google/gemma-2-2b", dtype=torch.float32)
    mdl.eval()
    todas = list(range(mdl.config.num_hidden_layers + 1))

    def centroides(frases, palavras):
        textos, spans = [], []
        for f in frases:
            for w in palavras:
                ini = f.index("{}")
                textos.append(f.format(w)); spans.append((ini, ini + len(w)))
        out = np.zeros((len(todas), len(textos), mdl.config.hidden_size))
        for b in range(0, len(textos), 64):
            enc = tok(textos[b:b + 64], return_tensors="pt", padding=True, return_offsets_mapping=True)
            off = enc.pop("offset_mapping")
            with torch.no_grad():
                hs = mdl(**enc, output_hidden_states=True).hidden_states
            for q in range(len(off)):
                a, z = spans[b + q]
                pos = [t for t, (s, e) in enumerate(off[q].tolist()) if e > s and s < z and e > a and enc.attention_mask[q, t]]
                assert pos, textos[b + q]
                for L in todas:
                    out[L, b + q] = hs[L][q, pos].mean(0).numpy()
        return out.reshape(len(todas), len(frases), len(palavras), -1).mean(1)

    t0 = time.time()
    res = {"n_pcs": N_PCS, "ordem_min": ORDEM_MIN, "linguas": {}}
    for lg, fams in LINGUAS.items():
        res["linguas"][lg] = {}
        for fam, (tipo, ws) in fams.items():
            C = centroides(FRASES[lg], ws)
            camadas = [{"camada": L, **medidas(C[L])} for L in todas]
            princ = [camadas[L] for L in CAMADAS_PRINCIPAIS]
            res["linguas"][lg][fam] = {
                "tipo": tipo, "palavras": ws, "camadas": camadas,
                "G_medio": round(float(np.mean([c["G"] for c in princ])), 3),
                "ordem_media": round(float(np.mean([c["ordem"] for c in princ])), 3)}
        print(f"{lg}: {time.time() - t0:.0f}s  " + "  ".join(
            f"{f}({v['tipo']}) G={v['G_medio']:.2f} ordem={v['ordem_media']:+.2f} onde={[c['onde'] for c in v['camadas'] if c['camada'] in CAMADAS_PRINCIPAIS]}"
            for f, v in res["linguas"][lg].items()), flush=True)

    L_ = res["linguas"]
    validas = lambda lgs: [l for l in lgs if L_[l]["dias"]["ordem_media"] >= ORDEM_MIN]
    cont, prop = validas(DIAS_CONTAGEM), validas(DIAS_PROPRIO)
    dec = {"dias_contagem_validas": cont, "dias_proprio_validas": prop}
    if len(cont) >= 3 and len(prop) >= 3:
        gc = [L_[l]["dias"]["G_medio"] for l in cont]
        gp = [L_[l]["dias"]["G_medio"] for l in prop]
        p = float(mannwhitneyu(gc, gp, alternative="greater", method="exact").pvalue)
        dec.update(G_contagem=gc, G_proprio=gp, p_grupo=round(p, 4), a_grupo=p <= 0.05)
    else:
        dec.update(p_grupo=None, a_grupo=None)
    ja = [(L_["ja"]["meses"]["camadas"][L]["G"], L_["ja"]["dias"]["camadas"][L]["G"]) for L in CAMADAS_PRINCIPAIS]
    ja_ok = L_["ja"]["dias"]["ordem_media"] >= ORDEM_MIN and L_["ja"]["meses"]["ordem_media"] >= ORDEM_MIN
    dec.update(japones_G_meses_dias=ja, b_japones=(all(m > d for m, d in ja) if ja_ok else None))
    dec["H5_apoio"] = bool(dec["a_grupo"]) and bool(dec["b_japones"])
    dec["inconclusivo"] = dec["a_grupo"] is None or dec["b_japones"] is None
    res["decisao"] = dec
    print("\n" + json.dumps(dec, ensure_ascii=False))
    with open(saida, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "sintetico":
        sintetico()
    else:
        modelo(sys.argv[2])
