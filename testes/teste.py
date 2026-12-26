#!/usr/bin/env python3
"""Testes do short "tira", sem rede e sem IA. Rodar: python3 testes/teste.py"""
import hashlib, json, subprocess, sys, tempfile, unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import tira

EX = RAIZ / "exemplo/short.json"


def roda(plano, *op):
    r = subprocess.run([sys.executable, str(RAIZ / "tira.py"), str(plano), *op], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


class Tira(unittest.TestCase):
    def plano(self, tmp, muda):
        J = json.loads(EX.read_text(encoding="utf-8"))
        for p in J["paradas"]:
            p["foto"] = str(EX.parent / p["foto"])
        for p in J["paradas"] + [J["fecho"]]:
            p.pop("voz", None), p.pop("tempos", None)
        J["fecho"]["capa"] = str(EX.parent / J["fecho"]["capa"])
        muda(J)
        a = Path(tmp) / "short.json"
        a.write_text(json.dumps(J), encoding="utf-8")
        return a

    def test_uma_foto_por_vez(self):
        """parada: nada da próxima cena aparece embaixo"""
        J = tira.carrega(EX)
        q = tira.quadro(J, J["P"][1]["fim"] - .5)
        self.assertEqual({q.getpixel((x, y)) for x in (10, 540, 1070) for y in (1700, 1800, 1919)}, {tira.PRETO})

    def test_a_troca_nunca_mostra_duas_fotos(self):
        """fotos de cor lisa: em nenhum quadro da rolagem as duas cores aparecem juntas"""
        from PIL import Image
        with tempfile.TemporaryDirectory() as t:
            cores = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
            def lisas(J):
                for i, p in enumerate(J["paradas"]):
                    a = Path(t) / f"{i}.png"
                    Image.new("RGB", (1200, 800), cores[i % 3]).save(a)
                    p["foto"] = str(a)
            J = tira.carrega(self.plano(t, lisas))
            for p in J["P"][1:-1]:
                viu = set()
                for n in range(int((p["t"] - tira.ROLA) * tira.FPS), int((p["t"] + tira.ROLA) * tira.FPS)):
                    borda = tira.quadro(J, n / tira.FPS).crop((20, tira.TOPO, 21, tira.H))   # à esquerda do texto
                    juntas = {c for px in borda.getdata() for c in range(3) if px[c] > 30 and px[c] == max(px) and min(px) < 15}
                    self.assertLessEqual(len(juntas), 1, f"duas fotos no segundo {n / tira.FPS:.2f}")
                    viu |= juntas
                self.assertEqual(len(viu), 2)       # a troca aconteceu dentro da janela medida

    def test_texto_fora_da_foto(self):
        J = tira.carrega(EX)
        self.assertGreater(tira.TOPO + tira.FOTO, 1000)
        for p in J["P"][:-1]:
            tm, ls, tf, fr = tira.arruma(tira.manchete(p), p["fala"])
            self.assertLessEqual(tira.FOTO + 92 + sum(map(len, ls)) * tm * 1.04 + 30 + len(fr) * tf * 1.32, tira.Y_FIM + 1)

    def test_palavras_acendem_em_ordem(self):
        for p in tira.carrega(EX)["P"]:
            self.assertEqual(p["palavras"], sorted(p["palavras"]))
            self.assertEqual(len(p["palavras"]), len(p["fala"].split()))

    def test_sem_voz_o_tempo_sai_do_texto(self):
        with tempfile.TemporaryDirectory() as t:
            J = tira.carrega(self.plano(t, lambda J: None))
            self.assertTrue(12 < J["total"] < 30)

    def test_folha(self):
        with tempfile.TemporaryDirectory() as t:
            rc, txt = roda(EX, "--folha", "--saida", t)
            self.assertEqual(rc, 0, txt)
            self.assertTrue((Path(t) / "folha.jpg").exists())

    def test_erros_dizem_o_que_falta(self):
        def longa(J): J["paradas"][0]["fala"] = "extraordinariamente " * 22
        def sem(J): J["paradas"][0].pop("manchete")
        def foto(J): J["paradas"][1]["foto"] = "nada.jpg"
        def demais(J): J["paradas"] *= 4
        for muda, espera in ((longa, "texto grande demais"), (sem, 'falta "manchete" na parada 1'), (foto, "arquivo não encontrado"), (demais, "de 2 a 8 paradas")):
            with tempfile.TemporaryDirectory() as t:
                rc, txt = roda(self.plano(t, muda), "--folha")
                self.assertNotEqual(rc, 0)
                self.assertIn(espera, txt)

    def test_nao_grava_por_cima_do_material(self):
        def capa(J): J["fecho"]["capa"] = "short-capa.jpg"
        with tempfile.TemporaryDirectory() as t:
            a = self.plano(t, capa)
            Path(t, "short-capa.jpg").write_bytes((EX.parent / "capa.jpg").read_bytes())
            rc, txt = roda(a, "--render")
            self.assertNotEqual(rc, 0)
            self.assertIn("arquivos do seu plano", txt)

    def test_render(self):
        """o MP4 do exemplo: tamanho, duração e som"""
        with tempfile.TemporaryDirectory() as t:
            soma = lambda: {a.name: hashlib.md5(a.read_bytes()).hexdigest() for a in [EX, EX.parent / "capa.jpg", *EX.parent.glob("fotos/*"), *EX.parent.glob("voz/*")]}
            antes = soma()
            rc, txt = roda(EX, "--render", "--saida", t)
            self.assertEqual(rc, 0, txt)
            self.assertEqual(antes, soma())
            i = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", f"{t}/short.mp4"], capture_output=True, text=True).stdout)
            v = next(s for s in i["streams"] if s["codec_type"] == "video")
            self.assertEqual((v["width"], v["height"]), (1080, 1920))
            self.assertTrue(any(s["codec_type"] == "audio" for s in i["streams"]))
            self.assertAlmostEqual(float(i["format"]["duration"]), tira.carrega(EX)["total"], delta=.2)


if __name__ == "__main__":
    unittest.main()
