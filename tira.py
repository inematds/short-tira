#!/usr/bin/env python3
"""Short "tira": fotos + frases viram um vídeo vertical (1080x1920, 30 fps) que chama para o vídeo longo.

Uma foto por vez, na largura toda. O texto fica sempre fora da foto. Quando a frase muda, a tira rola.
No fim, a capa do vídeo longo aparece num tocador, com a duração de verdade.

    python3 tira.py exemplo/short.json --folha     quadros para conferir (folha.jpg), em segundos
    python3 tira.py exemplo/short.json --render    short.mp4 e short-capa.jpg
    python3 tira.py exemplo/short.json --alinha    mede na voz a hora de cada palavra (precisa do openai-whisper)

Sem voz gravada, o tempo de cada parada sai do tamanho da frase. Precisa de Python 3.10+, ffmpeg, Pillow, NumPy e OpenCV.
"""
import argparse, json, math, os, subprocess, sys, tempfile, wave
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

AQUI = Path(__file__).resolve().parent
W, H, FPS, SR = 1080, 1920, 30, 44100
TOPO, FOTO = 236, 770            # cabeçalho fixo e altura da foto
PASSO = H - TOPO + FOTO          # a foto sai inteira por cima antes de a próxima entrar por baixo, mesmo na rolagem
X0, X1 = 64, 944                 # à direita de 944 ficam os botões do YouTube
Y_FIM = FOTO + 556               # abaixo disto o YouTube escreve o título
ROLA = .52                       # segundos de rolagem
PRETO, BRANCO, AMARELO = (12, 12, 16), (255, 255, 255), (250, 204, 21)
APAGADO, CINZA, LEGENDA = (138, 138, 150), (176, 176, 186), (226, 226, 232)
COR = {"branco": BRANCO, "amarelo": AMARELO}

limita = lambda x, a=0.0, b=1.0: max(a, min(b, x))


def suave(p):
    p = limita(p)
    return p * p * p * (p * (6 * p - 15) + 10)


def erro(msg):
    sys.exit("ERRO: " + msg)


# ---------- o plano ----------
def le_wav(arq):
    """qualquer áudio, em mono e 44,1 kHz"""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(arq), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if r.returncode:
        erro(f"não consegui ler o áudio {arq}: {r.stderr.decode(errors='replace')[-200:]}")
    return np.frombuffer(r.stdout, np.float32).copy()


def dura_fala(texto):
    return max(1.4, len(texto) / 14.5)


def tempos(p, ini, dur):
    """hora de cada palavra: a medida pelo --alinha ou, sem ela, dividida pelo tamanho das palavras"""
    ws = p["fala"].split()
    if len(p.get("tempos") or []) == len(ws):
        return [ini + t for t in p["tempos"]]
    pesos = [len(w) + 2 + (4 if w[-1] in ".,!?:;" else 0) for w in ws]
    soma, o = 0, []
    for x in pesos:
        o.append(ini + dur * soma / sum(pesos))
        soma += x
    return o


def carrega(arq):
    base = Path(arq).resolve().parent
    J = json.loads(Path(arq).read_text(encoding="utf-8"))
    for k in ("serie", "linha", "paradas", "fecho"):
        if not J.get(k):
            erro(f'falta "{k}" no {Path(arq).name}')
    if not 2 <= len(J["paradas"]) <= 8:
        erro("use de 2 a 8 paradas: short curto é o que funciona")
    fecho = dict(J["fecho"], tipo="fecho")
    fecho.setdefault("chamada", ["VÍDEO COMPLETO", "NO CANAL"])
    fecho.setdefault("fala", "O vídeo completo está no canal.")
    P, t = [dict(p, tipo="parada") for p in J["paradas"]] + [fecho], 0.35
    for i, p in enumerate(P):
        for k in (("foto", "fala", "manchete") if p["tipo"] == "parada" else ("capa", "titulo")):
            if not p.get(k):
                erro(f'falta "{k}" na parada {i + 1}')
        for k in ("foto", "capa", "voz"):
            if p.get(k):
                p[k] = str(base / p[k])
                if not Path(p[k]).exists():
                    erro(f"arquivo não encontrado: {p[k]}")
        dur = len(le_wav(p["voz"])) / SR if p.get("voz") else dura_fala(p["fala"])
        p["ini"], p["fim"] = t, t + dur
        p["t"] = 0.0 if i == 0 else t - .14
        p["palavras"] = tempos(p, t, dur)
        t += dur + float(p.get("pausa", .3 if p["tipo"] == "parada" else 0))
    J.update(P=P, base=base, total=round(P[-1]["fim"] + 1.7, 3))
    if J.get("musica"):
        J["musica"] = str(base / J["musica"])
        if not Path(J["musica"]).exists():
            erro(f"arquivo não encontrado: {J['musica']}")
    if J["total"] > 60:
        erro(f"o short ficou com {J['total']:.0f} s: corte frases até caber em 60 s (o ideal é de 15 a 25)")
    return J


# ---------- texto ----------
@lru_cache(512)
def fonte(tam, peso=800):
    f = ImageFont.truetype(str(AQUI / "fontes/Sora.ttf"), tam)
    f.set_variation_by_axes([peso])
    return f


@lru_cache(4096)
def quebra(texto, larg, tam, peso, maximo):
    """no menor número de linhas e equilibradas; None se não couber"""
    F, ws = fonte(tam, peso), texto.split()
    m = len(ws)
    L = [[F.getlength(" ".join(ws[a:b + 1])) for b in range(m)] for a in range(m)]
    for k in range(1, min(maximo, m) + 1):
        @lru_cache(None)
        def melhor(a, r):
            if r == 1:
                return ((larg - L[a][m - 1]) ** 2, (m,)) if L[a][m - 1] <= larg else (1e18, ())
            o = (1e18, ())
            for b in range(a, m - r + 1):
                if L[a][b] > larg:
                    break
                c, z = melhor(b + 1, r - 1)
                c += (larg - L[a][b]) ** 2 + (larg ** 2 * .12 if len(ws[b].strip(".,!?")) <= 2 else 0)
                if c < o[0]:
                    o = (c, (b + 1,) + z)
            return o
        c, cortes = melhor(0, k)
        if c < 1e18:
            a = (0,) + cortes
            return [" ".join(ws[x:y]) for x, y in zip(a, a[1:])]
    return None


def manchete(p):
    """aceita "TEXTO" ou [["TEXTO", "branco"], ["TEXTO", "amarelo"]]"""
    m = p["manchete"]
    m = [[m, "amarelo"]] if isinstance(m, str) else m
    return tuple((t.upper(), COR.get(c, BRANCO)) for t, c in m)


@lru_cache(64)
def arruma(man, fala):
    """a maior manchete que cabe com a frase falada embaixo dela"""
    larg, alt = X1 - X0, Y_FIM - FOTO - 92
    for tf in (48, 44, 40, 36):
        fr = quebra(fala, larg, tf, 600, 5)
        if not fr:
            continue
        for tm in range(190, 59, -2):
            ls = [quebra(t, larg, tm, 800, 2) for t, _ in man]
            if all(ls):
                n = sum(map(len, ls))
                if n <= 3 and n * tm * 1.04 + 30 + len(fr) * tf * 1.32 <= alt:
                    return tm, ls, tf, fr
    erro(f'texto grande demais para a tela: "{" / ".join(t for t, _ in man)}" com "{fala}"')


def acende(d, p, linhas, tam, y, t):
    """a frase inteira já está na tela e acende palavra por palavra, junto com a voz"""
    F, k = fonte(tam, 600), 0
    for l in linhas:
        x = X0
        for w in l.split():
            a = p["palavras"][k]
            b = p["palavras"][k + 1] if k + 1 < len(p["palavras"]) else p["fim"]
            d.text((x, y + tam * .66), w, font=F, anchor="lm", fill=APAGADO if t < a - .04 else AMARELO if t < b - .04 else BRANCO)
            x += F.getlength(w + " ")
            k += 1
        y += tam * 1.32


# ---------- fotos ----------
@lru_cache(24)
def janela(arq, foco):
    """a foto na largura toda, com 7% de folga para o movimento. "foco" vai de 0 (topo) a 1 (pé)"""
    im = np.asarray(ImageOps.exif_transpose(Image.open(arq)).convert("RGB"))
    h, w = im.shape[:2]
    r = W / FOTO
    cw, ch = (h * r, h) if w / h > r else (w, w / r)
    y, x = (h - ch) * (foco if foco is not None else .5 if w >= h else .22), (w - cw) / 2
    return cv2.resize(im[int(y):int(y + ch), int(x):int(x + cw)], (int(W * 1.07), int(FOTO * 1.07)), interpolation=cv2.INTER_LANCZOS4)


def foto(p, i, t):
    im = janela(p["foto"], p.get("foco"))
    h, w = im.shape[:2]
    q = limita((t - p["t"]) / max(.1, p["fim"] + .6 - p["t"]))
    M = np.float32([[1, 0, (w - W) * (q if i % 2 else 1 - q)], [0, 1, (h - FOTO) * (.25 + .5 * q)]])
    return Image.fromarray(cv2.warpAffine(im, M, (W, FOTO), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))


# ---------- as telas ----------
def tela(J, i, t):
    p = J["P"][i]
    im = Image.new("RGB", (W, PASSO), PRETO)
    d = ImageDraw.Draw(im)
    if p["tipo"] == "fecho":
        return fecho(J, p, im, d, t)
    im.paste(foto(p, i, t), (0, 0))
    y = FOTO + 34
    if p.get("legenda"):
        tl = 35
        while fonte(tl, 500).getlength(p["legenda"]) > X1 + 8 - X0:
            tl -= 1
        d.text((X0, y - 4), p["legenda"], font=fonte(tl, 500), fill=LEGENDA, anchor="lt")
    y += 58
    man = manchete(p)
    tm, ls, tf, fr = arruma(man, p["fala"])
    for (_, cor), linhas in zip(man, ls):
        for l in linhas:
            d.text((X0 - 4, y + tm * .5), l, font=fonte(tm), fill=cor, anchor="lm")
            y += tm * 1.04
    acende(d, p, fr, tf, y + 30, t)
    return im


def fecho(J, p, im, d, t):
    """a capa de verdade do vídeo longo, para a pessoa reconhecer no canal"""
    im.paste(ImageOps.fit(Image.open(p["capa"]).convert("RGB"), (W, 608), Image.LANCZOS), (0, 0))
    d.rectangle((0, 608, W, 708), fill=(26, 26, 32))
    d.polygon([(X0, 632), (X0, 684), (X0 + 46, 658)], fill=AMARELO)
    dur = str(p.get("duracao", ""))
    fim = 880 if dur else W - X0
    d.rounded_rectangle((150, 652, fim, 664), 6, fill=(86, 86, 96))
    x = 150 + (fim - 150) * .10 * limita((t - p["t"]) / (J["total"] - p["t"]))
    d.rounded_rectangle((150, 652, max(168, x), 664), 6, fill=AMARELO)
    d.ellipse((x - 13, 645, x + 13, 671), fill=AMARELO)
    if dur:
        d.text((W - X0, 658), dur, font=fonte(36, 600), fill=BRANCO, anchor="rm")
    y, tam = 772, min(130, *(int(100 * (X1 - X0) / fonte(100).getlength(l)) for l in p["chamada"]))
    for l in p["chamada"]:
        d.text((X0 - 4, y + tam * .5), l, font=fonte(tam), fill=AMARELO, anchor="lm")
        y += tam * 1.08
    y += 22
    for tm in range(48, 28, -2):
        ls = quebra(p["titulo"], X1 - X0, tm, 600, 3)
        if ls:
            break
    else:
        erro("título do vídeo longo comprido demais para o fecho")
    for l in ls:
        d.text((X0, y), l, font=fonte(tm, 600), fill=BRANCO, anchor="lt")
        y += tm * 1.28
    d.text((X0, y + 22), p.get("perfil", ""), font=fonte(42, 700), fill=CINZA, anchor="lt")
    return im


@lru_cache(1)
def cabeca(serie, numero, linha):
    im = Image.new("RGB", (W, TOPO), PRETO)
    d = ImageDraw.Draw(im)
    tam = 36
    while fonte(tam).getlength(f"{serie} {numero}") > X1 + 8 - X0:
        tam -= 1
    d.text((X0, 132), serie, font=fonte(tam), fill=AMARELO, anchor="lm")
    d.text((X0 + fonte(tam).getlength(serie + " ") + 6, 132), numero, font=fonte(tam), fill=BRANCO, anchor="lm")
    tam = 32
    while fonte(tam, 500).getlength(linha) > X1 + 8 - X0:
        tam -= 1
    d.text((X0, 184), linha, font=fonte(tam, 500), fill=(222, 222, 228), anchor="lm")
    return np.asarray(im)


def camera(J, t):
    """posição na tira, em paradas: começa a rolar um pouco antes da frase"""
    return sum(suave((t - (p["t"] - ROLA * .55)) / ROLA) for p in J["P"][1:])


def quadro(J, t):
    c0, c1 = camera(J, t), camera(J, t + 1 / FPS)
    b = np.empty((H, W, 3), np.float32)
    b[:] = PRETO
    for i in range(len(J["P"])):
        y = round(TOPO + (i - c0) * PASSO)
        if y >= H or y + PASSO <= TOPO:
            continue
        a = np.asarray(tela(J, i, t)).astype(np.float32) * (1 - .62 * (1 - (1 - limita(abs(i - c0))) ** 3))
        y0, y1 = max(0, y), min(H, y + PASSO)
        b[y0:y1] = a[y0 - y:y1 - y]
    k = int((c1 - c0) * PASSO * .45) | 1
    if k > 3:
        b[TOPO:] = cv2.blur(b[TOPO:], (1, k))      # rastro da rolagem
    b[:TOPO] = cabeca(J["serie"].upper(), J.get("numero", ""), J["linha"])
    return Image.fromarray(np.clip(b, 0, 255).astype(np.uint8))


# ---------- som ----------
def filtro(J):
    return f"volume={J['ganho']:.2f}dB,alimiter=limit=0.80:level=disabled"


def som(J, sai):
    """voz no centro, música baixa enquanto alguém fala, volume final em -14 LUFS"""
    n = int(J["total"] * SR)
    voz, mus = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for p in J["P"]:
        if p.get("voz"):
            v, a = le_wav(p["voz"]), int(p["ini"] * SR)
            voz[a:a + len(v)] += v[:n - a]
    if J.get("musica"):
        m = le_wav(J["musica"])[int(float(J.get("musica_inicio", 0)) * SR):]
        if len(m) < SR:
            erro("a música acaba antes do ponto pedido em musica_inicio")
        m = np.tile(m, math.ceil(n / len(m)))[:n]
        g = np.full(n, .55 if not voz.any() else .32, np.float32)
        for p in J["P"]:
            if p.get("voz"):
                g[int(max(0, p["ini"] - .15) * SR):int((p["fim"] + .1) * SR)] = .11
        g = np.convolve(g, np.ones(SR // 5, np.float32) / (SR // 5), "same")
        r = int(.8 * SR)
        g[-r:] *= np.linspace(1, 0, r)
        mus = m * g
    x = voz + mus
    if not x.any():
        return False
    x = np.clip(x / max(1e-6, np.abs(x).max()) * .8, -1, 1)
    with wave.open(str(sai), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((x * 32767).astype("<i2").tobytes())
    J["ganho"] = 0.0
    for _ in range(3):                       # o limitador tira um pouco de volume: mede de novo com ele ligado
        med = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(sai), "-af", f"{filtro(J)},ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        J["ganho"] += limita(-14 - float([l.split()[1] for l in med.splitlines() if l.strip().startswith("I:")][-1]), -20, 20)
    return True


def alinha(arq):
    """opcional: mede na voz a hora de cada palavra e grava em "tempos" no próprio short.json"""
    try:
        import whisper
    except ImportError:
        erro("instale o openai-whisper para usar --alinha (sem ele, o tempo é dividido pelo tamanho das palavras)")
    base, J = Path(arq).resolve().parent, json.loads(Path(arq).read_text(encoding="utf-8"))
    mod = whisper.load_model(J.get("whisper", "small"))
    for p in J["paradas"] + [J["fecho"]]:
        if not p.get("voz") or not p.get("fala"):
            continue
        r = mod.transcribe(str(base / p["voz"]), language=J.get("idioma", "pt"), word_timestamps=True, initial_prompt=p["fala"])
        ouviu = [w for s in r["segments"] for w in s["words"]]
        if len(ouviu) == len(p["fala"].split()):
            p["tempos"] = [round(float(w["start"]), 2) for w in ouviu]
        else:
            p.pop("tempos", None)
            print(f'aviso: ouvi {len(ouviu)} palavras em "{p["fala"]}"; o tempo dela fica dividido por igual')
    Path(arq).write_text(json.dumps(J, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------- saída ----------
def trecho(a):
    arq, k, i0, i1, pasta = a
    cv2.setNumThreads(1)
    J, sai = carrega(arq), f"{pasta}/{k:02d}.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", sai], stdin=subprocess.PIPE)
    for i in range(i0, i1):
        p.stdin.write(quadro(J, i / FPS).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("o ffmpeg falhou")
    return sai


def protege(J, *saidas):
    """nunca gravar por cima de um arquivo que o plano usa"""
    usa = {Path(p[k]).resolve() for p in J["P"] for k in ("foto", "capa", "voz") if p.get(k)} | ({Path(J["musica"]).resolve()} if J.get("musica") else set())
    for s in saidas:
        if s.resolve() in usa:
            erro(f"{s.name} é um dos arquivos do seu plano: mude o nome dele ou use --saida com outra pasta")


def render(arq, sai):
    J = carrega(arq)
    protege(J, sai / "short.mp4", sai / "short-capa.jpg")
    n = int(J["total"] * FPS)
    proc = min(6, os.cpu_count() or 1)
    partes = proc * 2
    with tempfile.TemporaryDirectory() as tmp:
        tem = som(J, f"{tmp}/som.wav")
        with get_context("spawn").Pool(proc) as po:
            seg = po.map(trecho, [(arq, k, n * k // partes, n * (k + 1) // partes, tmp) for k in range(partes)], chunksize=1)
        Path(tmp, "lista.txt").write_text("".join(f"file '{s}'\n" for s in seg))
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{tmp}/lista.txt"]
        if tem:
            cmd += ["-i", f"{tmp}/som.wav", "-map", "0:v", "-map", "1:a", "-af", filtro(J), "-c:a", "aac", "-b:a", "192k", "-ar", str(SR)]
        novo = sai / "novo.mp4"
        subprocess.run(cmd + ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), "-t", str(n / FPS), "-movflags", "+faststart", str(novo)], check=True)
        os.replace(novo, sai / "short.mp4")
    quadro(J, 0).save(sai / "short-capa.jpg", quality=90)
    print(f"pronto: {sai / 'short.mp4'} ({n / FPS:.1f} s{'' if tem else ', sem som'})")


def folha(arq, sai):
    J = carrega(arq)
    protege(J, sai / "folha.jpg")
    ts = sorted({round(x, 2) for i, p in enumerate(J["P"]) for x in ((p["t"] + (.4 if i else 0)), (J["P"][i + 1]["t"] - .4 if i + 1 < len(J["P"]) else J["total"] - .3))})
    c = min(5, len(ts))
    S = Image.new("RGB", (c * 370, math.ceil(len(ts) / c) * 680), (60, 60, 60))
    d = ImageDraw.Draw(S)
    for k, t in enumerate(ts):
        x, y = k % c * 370 + 5, k // c * 680
        S.paste(quadro(J, t).resize((360, 640), Image.LANCZOS), (x, y + 34))
        d.text((x + 4, y + 5), f"{t:.2f} s", font=fonte(20, 600), fill=AMARELO)
    S.save(sai / "folha.jpg", quality=88)
    print(f"{len(ts)} quadros em {sai / 'folha.jpg'} · o short terá {J['total']:.1f} s")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="fotos + frases viram um short que chama para o vídeo longo")
    a.add_argument("plano", help="o arquivo short.json")
    a.add_argument("--saida", help="pasta de saída (padrão: a pasta do short.json)")
    g = a.add_mutually_exclusive_group(required=True)
    for x in ("--folha", "--render", "--alinha"):
        g.add_argument(x, action="store_true")
    o = a.parse_args()
    destino = Path(o.saida).resolve() if o.saida else Path(o.plano).resolve().parent
    destino.mkdir(parents=True, exist_ok=True)
    alinha(o.plano) if o.alinha else (render if o.render else folha)(str(Path(o.plano).resolve()), destino)
