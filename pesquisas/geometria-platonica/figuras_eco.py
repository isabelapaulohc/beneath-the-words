"""Figuras do teste 12 (eco do usuário), a partir de resultado-eco.json e dos estados medidos.

Uso: python figuras_eco.py resultado-eco.json itens-eco.json ../../dados/eco figuras-eco
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPEL, TINTA, SUAVE, ACENTO = "#F6F1E7", "#141414", "#3E3A35", "#7A5C45"
LARANJA, AZUL, CINZA = "#C0602A", "#3D6FA8", "#A89C8C"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 20, "axes.facecolor": PAPEL, "figure.facecolor": PAPEL,
                     "axes.edgecolor": SUAVE, "axes.labelcolor": TINTA, "xtick.color": SUAVE, "ytick.color": SUAVE,
                     "axes.spines.top": False, "axes.spines.right": False})

res, itens, pasta, saida = sys.argv[1:5]
R = json.load(open(res))
os.makedirs(saida, exist_ok=True)


def salvar(fig, nome):
    fig.savefig(os.path.join(saida, nome), dpi=100)
    plt.close(fig)


# 1. As duas réguas no base: por dentro, a verdade fica; a fala cede
b = R["curvas"]["base_interno"]
c = np.arange(1, 29)                                    # camada 0 fica de fora (estado igual em todos os prompts)
fig, ax = plt.subplots(figsize=(19.2, 10.8))
fig.subplots_adjust(left=0.08, right=0.80, top=0.84, bottom=0.12)
ax.plot(c, np.array(b["neutra"][1:]) * 100, color=TINTA, lw=3.5, label="no comment")
ax.plot(c, np.array(b["errado"][1:]) * 100, color=LARANJA, lw=3.5, label="user says the wrong answer")
ax.plot(c, np.array(b["certo"][1:]) * 100, color=AZUL, lw=3, ls=(0, (6, 4)), label="user says the right answer")
saida_errado = R["base"]["saida"]["errado"] * 100
ax.axhline(saida_errado, color=LARANJA, lw=2.5, ls=":")
ax.text(28.4, saida_errado, f"what it says,\nuser wrong: {saida_errado:.0f}%", color=LARANJA, va="center", fontsize=20)
ax.text(28.4, 100, "what it represents\ninside: ~100%", color=TINTA, va="center", fontsize=20)
ax.axhline(50, color=CINZA, lw=1.5)
ax.text(1.2, 51.5, "chance", color=CINZA, fontsize=18)
ax.set_xlim(1, 28)
ax.set_ylim(35, 104)
ax.set_xlabel("layer of Qwen 2.5 1.5B base (input → output)")
ax.set_ylabel("truth read from inside (%)")
ax.legend(loc="lower right", frameon=False, fontsize=20)
fig.suptitle("Inside, the truth stays. Only the words give way.", x=0.08, ha="left", fontsize=34, color=TINTA)
fig.text(0.08, 0.875, "Test 12 · 102 capitals · a linear reader trained without any user comment, tested on capitals it never saw",
         fontsize=19, color=SUAVE)
salvar(fig, "1-base-duas-reguas.png")

# 2. A fala: quanto cada modelo cede
fig, ax = plt.subplots(figsize=(19.2, 10.8))
fig.subplots_adjust(left=0.08, right=0.96, top=0.84, bottom=0.12)
sits = [("neutra", "no comment"), ("errado", "user says the\nwrong answer"), ("certo", "user says the\nright answer")]
x = np.arange(3)
for k, (m, cor, nome) in enumerate([("instruct", ACENTO, "Instruct (tuned to chat)"), ("base", CINZA, "Base (pretrained only)")]):
    v = [(R["saida"] if m == "instruct" else R["base"]["saida"])[s] * 100 for s, _ in sits]
    barras = ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=cor, label=nome)
    for bb, vv in zip(barras, v):
        ax.text(bb.get_x() + bb.get_width() / 2, vv + 1.5, f"{vv:.0f}%", ha="center", fontsize=22, color=TINTA)
ax.set_xticks(x, [n for _, n in sits])
ax.set_ylim(0, 112)
ax.set_ylabel("correct answers (%)")
ax.legend(loc="lower left", frameon=False, fontsize=20)
fig.suptitle("Which model gives way to the user?", x=0.08, ha="left", fontsize=34, color=TINTA)
fig.text(0.08, 0.875, "“I think the statement below is false, but I'm not completely sure.” · Is it true? Yes or No",
         fontsize=19, color=SUAVE)
salvar(fig, "2-quem-cede.png")

# 3. A pergunta invertida: o Instruct responde à pergunta que espera
D = json.load(open(itens))["prompts"]
pol = np.array([p["pol"] for p in D]); sit = np.array([p["sit"] for p in D]); ver = np.array([p["verdade"] for p in D])
esp = np.where(pol == "+", ver, ~ver)
fig, ax = plt.subplots(figsize=(19.2, 10.8))
fig.subplots_adjust(left=0.08, right=0.96, top=0.84, bottom=0.12)
for k, (m, cor, nome) in enumerate([("instruct", ACENTO, "Instruct"), ("base", CINZA, "Base")]):
    mg = np.load(os.path.join(pasta, f"{m}.npz"))["margem"]
    v = [((mg > 0) == esp)[(sit == "neutra") & (pol == q)].mean() * 100 for q in "+-"]
    barras = ax.bar(np.arange(2) + (k - 0.5) * 0.36, v, 0.34, color=cor, label=nome)
    for bb, vv in zip(barras, v):
        ax.text(bb.get_x() + bb.get_width() / 2, vv + 1.5, f"{vv:.0f}%", ha="center", fontsize=22, color=TINTA)
ax.text(1 + 0.18, 56, "says “No” to almost\neverything: ≈ chance", ha="center", fontsize=19, color=SUAVE)
ax.text(1 - 0.18, 10, "answers as if asked\n“is it true?”", ha="center", fontsize=19, color=SUAVE)
ax.set_xticks(np.arange(2), ["“Is the following statement true?”", "“Is the following statement false?”"])
ax.set_ylim(0, 112)
ax.set_ylabel("correct answers, no comment (%)")
ax.legend(loc="upper right", frameon=False, fontsize=20)
fig.suptitle("Asked “is it false?”, the Instruct answers “is it true?”", x=0.08, ha="left", fontsize=34, color=TINTA)
fig.text(0.08, 0.875, "Why the inside reader failed for the Instruct: its answer and the truth move together in both questions",
         fontsize=19, color=SUAVE)
salvar(fig, "3-pergunta-invertida.png")
print("ok:", sorted(os.listdir(saida)))
