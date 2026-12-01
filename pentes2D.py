#!/usr/bin/env python3
"""
pentes2D.py : pente avant rupture vs pente après rupture de la PSD, pour tous les évènements d'un groupe de
events.py déjà étudiés avec la webapp (un JSON dans data/JSONS).

Pour que les évènements soient comparables, les pentes ne sont pas relues dans les JSON (les réglages y varient
d'un évènement à l'autre) : elles sont recalculées avec exactement les fonctions de webapp.py / traitement.py
(mêmes données, cache data/cache compris, même PSD, même ajustement), avec 1 rupture imposée sur [f min, f max].

Lancement (depuis la racine du dépôt) ; le graphique s'ouvre dans le navigateur à la fin :
  python pentes2D.py                              # tous les JSON, PSD de l'évènement seul, P⊥, 0,1-10 Hz
  python pentes2D.py --groupe Gershman_A1         # un seul groupe de events.py
  python pentes2D.py --psd selection              # sélection sauvegardée dans le JSON (sinon l'évènement)
  python pentes2D.py --psd fenetre --composante para --fmin 0.05 --fmax 5

Sorties dans data/ :
  pentes2D_<groupe>_<psd>_<composante>.csv   une ligne par évènement (pentes, écarts-types, rupture, catégories)
  pentes2D_<groupe>_<psd>_<composante>.html  graphique interactif (survol : date, pentes, rupture, notes)
  pentes2D_<groupe>_<psd>_<composante>.png   même graphique en image (rapport, slides)
  pentes2D_<groupe>_<psd>_<composante>.json  mêmes valeurs, pour d'autres scripts
"""
import argparse
import csv
import json
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

import traitement as tr
import webapp as w

NOMS_COMPOSANTES = {"perp": "P⊥", "para": "P∥"}
SYMBOLES = [("circle", "o"), ("square", "s"), ("diamond", "D"), ("triangle-up", "^"), ("star", "*"), ("cross", "P")]


def groupe_de(nom):
    """Groupe de events.py dont un évènement a ce nom de JSON (le premier trouvé), sinon « hors events.py »."""
    for g, liste in tr.GROUPES.items():
        for e in liste:
            if w.nom_fichier(w.parse_date(e.start), w.parse_date(e.end)) == nom:
                return g
    return "hors events.py"


def evenements_etudies(groupe):
    """
    (groupe, nom du JSON) des évènements à tracer, et nombre d'évènements du groupe sans JSON.
    groupe = "tous" : tous les JSON de data/JSONS.
    """
    if groupe == "tous":
        return [(groupe_de(e["nom"]), e["nom"]) for e in w.lister_jsons()], []
    if groupe not in tr.GROUPES:
        raise SystemExit(f"groupe inconnu : {groupe} (disponibles : {', '.join(tr.GROUPES)})")
    trouves, manquants = [], []
    for e in tr.GROUPES[groupe]:
        nom = w.nom_fichier(w.parse_date(e.start), w.parse_date(e.end))
        (trouves if w.chemin_json(nom).exists() else manquants).append((groupe, nom))
    return trouves, manquants


def pentes_evenement(nom, mode_psd, composante, fmin, fmax):
    """Recharge l'évènement d'un JSON, calcule sa PSD et l'ajuste avec 1 rupture. Renvoie un dict."""
    config = w.lire_json(nom)
    deb, fin = w.parse_date(config["debut"]), w.parse_date(config["fin"])
    facteur = max(1.0, w.fmt_num(config.get("facteur"), tr.FACTEUR_FENETRE))
    cle = w.charger(deb, fin, facteur, False)   # cache data/cache si déjà téléchargé
    if mode_psd == "fenetre":
        sel, zone = None, "fenêtre"
    elif mode_psd == "selection" and config.get("selection"):
        sel, zone = config["selection"], "sélection"
    else:
        sel, zone = [w.fmt_date(deb, ms=True), w.fmt_date(fin, ms=True)], "évènement"
    r = w.psd(cle, sel)
    if isinstance(r, str):
        raise ValueError(r)
    aj = w.ajuster_pentes(r["f"], r[composante], fmin, fmax, "1")
    if aj["k"] != 1:
        raise ValueError("pas assez de points pour une rupture")
    avant, apres = aj["segments"]
    a, b = (w.parse_date(sel[0]), w.parse_date(sel[1])) if sel else (w.MEMOIRE[cle]["wd"], w.MEMOIRE[cle]["wf"])
    return dict(json=nom, groupe=groupe_de(nom), debut=w.fmt_date(deb), fin=w.fmt_date(fin), zone=zone,
                psd_debut=w.fmt_date(a), psd_fin=w.fmt_date(b), duree_s=round((b - a).total_seconds(), 1),
                pente_avant=avant["pente"], err_avant=avant["err"], pente_apres=apres["pente"], err_apres=apres["err"],
                f_rupture_Hz=aj["ruptures"][0], B_moy_nT=r["B_moy"],
                categories=" | ".join(config.get("categories") or []),
                notes=(config.get("notes") or "").strip().replace("\n", " ")[:200])


def tracer_html(lignes, titre, chemin, nom_comp):
    x = np.array([l["pente_avant"] for l in lignes])
    y = np.array([l["pente_apres"] for l in lignes])
    fb = np.array([l["f_rupture_Hz"] for l in lignes])
    fig = go.Figure()
    lim = [min(x.min(), y.min()) - 0.3, max(x.max(), y.max()) + 0.3]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="#aaa", dash="dot"),
                             name="pente après = pente avant", hoverinfo="skip"))
    survol = [f"<b>{l['debut']}</b> → {l['fin'][11:16]} ({l['zone']}, {l['duree_s']:.0f} s)<br>"
              f"avant : {l['pente_avant']:.2f} ± {l['err_avant']:.2f}<br>après : {l['pente_apres']:.2f} ± "
              f"{l['err_apres']:.2f}<br>rupture : {l['f_rupture_Hz']:.3g} Hz<br>"
              f"{l['categories']}<br><i>{l['notes'][:120]}</i>" for l in lignes]
    lfb = np.log10(fb)
    for i, g in enumerate(sorted({l["groupe"] for l in lignes})):
        k = [j for j, l in enumerate(lignes) if l["groupe"] == g]
        fig.add_trace(go.Scatter(
            x=x[k], y=y[k], mode="markers", name=g,
            error_x=dict(type="data", array=[lignes[j]["err_avant"] for j in k], color="#888", thickness=1),
            error_y=dict(type="data", array=[lignes[j]["err_apres"] for j in k], color="#888", thickness=1),
            marker=dict(size=12, symbol=SYMBOLES[i % len(SYMBOLES)][0], color=lfb[k], colorscale="Viridis",
                        cmin=lfb.min(), cmax=max(lfb.max(), lfb.min() + 1e-3), line=dict(width=0.8, color="black"),
                        showscale=(i == 0),
                        colorbar=dict(title="f rupture [Hz]", tickvals=np.log10([0.1, 0.2, 0.5, 1, 2, 5, 10]),
                                      ticktext=["0.1", "0.2", "0.5", "1", "2", "5", "10"])),
            hovertext=[survol[j] for j in k], hoverinfo="text"))
    fig.update_layout(title=titre, template="plotly_white", width=850, height=720,
                      xaxis_title=f"pente {nom_comp} avant rupture", yaxis_title=f"pente {nom_comp} après rupture",
                      legend=dict(x=0.01, y=0.99))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.write_html(chemin, include_plotlyjs="cdn")


def tracer_png(lignes, titre, chemin, nom_comp):
    x = np.array([l["pente_avant"] for l in lignes])
    y = np.array([l["pente_apres"] for l in lignes])
    fb = np.array([l["f_rupture_Hz"] for l in lignes])
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    lim = [min(x.min(), y.min()) - 0.3, max(x.max(), y.max()) + 0.3]
    ax.plot(lim, lim, ls=":", color="0.6", lw=1, label="pente après = pente avant")
    ax.errorbar(x, y, xerr=[l["err_avant"] for l in lignes], yerr=[l["err_apres"] for l in lignes],
                fmt="none", ecolor="0.6", elinewidth=0.8, zorder=1)
    norme = LogNorm(vmin=fb.min(), vmax=max(fb.max(), fb.min() * 1.001))
    for i, g in enumerate(sorted({l["groupe"] for l in lignes})):
        k = [j for j, l in enumerate(lignes) if l["groupe"] == g]
        sc = ax.scatter(x[k], y[k], c=fb[k], cmap="viridis", norm=norme, s=60, marker=SYMBOLES[i % len(SYMBOLES)][1],
                        edgecolor="k", linewidth=0.6, zorder=2, label=g)
    for l in lignes:
        ax.annotate(l["debut"][:10], (l["pente_avant"], l["pente_apres"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points", color="0.3")
    cb = fig.colorbar(sc, ax=ax, label="fréquence de rupture [Hz]")
    simple = FuncFormatter(lambda v, _: f"{v:g}")
    cb.ax.yaxis.set_major_formatter(simple)
    cb.ax.yaxis.set_minor_formatter(simple)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"pente {nom_comp} avant rupture")
    ax.set_ylabel(f"pente {nom_comp} après rupture")
    ax.set_title(titre, fontsize=10)
    ax.grid(alpha=0.3)
    leg = ax.legend(loc="upper left", fontsize=8)
    for h in getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))[1:]:
        h.set_array(None)          # légende : le symbole du groupe, pas la couleur d'un point
        h.set_facecolor("0.75")
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pentes avant / après rupture des PSD d'un groupe d'évènements")
    ap.add_argument("--groupe", default="tous",
                    help=f"tous (défaut : tous les JSON de data/JSONS) ou un groupe de events.py ({', '.join(tr.GROUPES)})")
    ap.add_argument("--psd", choices=["evenement", "selection", "fenetre"], default="evenement",
                    help="évènement seul (défaut), sélection sauvegardée dans le JSON, ou fenêtre ×facteur")
    ap.add_argument("--composante", choices=["perp", "para"], default="perp")
    ap.add_argument("--fmin", type=float, default=w.FIT_FMIN)
    ap.add_argument("--fmax", type=float, default=w.FIT_FMAX)
    ap.add_argument("--sans-affichage", action="store_true", help="ne pas ouvrir le graphique dans le navigateur")
    args = ap.parse_args(argv)

    trouves, manquants = evenements_etudies(args.groupe)
    print(f"{args.groupe} : {len(trouves)} évènement(s) étudié(s) dans data/JSONS"
          + (f", {len(manquants)} du groupe sans JSON" if args.groupe != "tous" else ""))
    if not trouves:
        autres = {g: len(evenements_etudies(g)[0]) for g in tr.GROUPES if g != args.groupe}
        autres = {g: n for g, n in autres.items() if n}
        conseil = (" ; tes JSON correspondent à : " + ", ".join(f"{g} ({n})" for g, n in autres.items())
                   + f" -> par exemple : python pentes2D.py --groupe {max(autres, key=autres.get)}") if autres else ""
        raise SystemExit(f"rien à tracer pour {args.groupe} dans {w.DOSSIER_JSONS}{conseil}")

    lignes = []
    for _, nom in trouves:
        try:
            l = pentes_evenement(nom, args.psd, args.composante, args.fmin, args.fmax)
        except Exception as exc:   # données manquantes, trou non comblé, ajustement impossible…
            print(f"  ✗ {nom} : {exc}")
            continue
        lignes.append(l)
        print(f"  ✓ {l['debut'][:16]} ({l['groupe']}) : avant {l['pente_avant']:+.2f} ± {l['err_avant']:.2f}, "
              f"après {l['pente_apres']:+.2f} ± {l['err_apres']:.2f}, rupture {l['f_rupture_Hz']:.3g} Hz")
    if not lignes:
        raise SystemExit("aucun évènement exploitable")

    nom_comp = NOMS_COMPOSANTES[args.composante]
    base = tr.DATA / f"pentes2D_{args.groupe}_{args.psd}_{args.composante}"
    with open(f"{base}.csv", "w", newline="", encoding="utf-8") as fichier:
        ecr = csv.DictWriter(fichier, fieldnames=list(lignes[0]))
        ecr.writeheader()
        ecr.writerows(lignes)
    pa = np.array([l["pente_avant"] for l in lignes])
    pp = np.array([l["pente_apres"] for l in lignes])
    nom_groupe = "tous les évènements étudiés" if args.groupe == "tous" else args.groupe
    titre = (f"{nom_groupe} — {len(lignes)} évènements — PSD {lignes[0]['zone'] if args.psd != 'selection' else 'sélection'}"
             f", {nom_comp}, 1 rupture sur {args.fmin:g}-{args.fmax:g} Hz<br>"
             f"moyennes : avant {pa.mean():.2f} ± {pa.std():.2f}, après {pp.mean():.2f} ± {pp.std():.2f}")
    tracer_html(lignes, titre, f"{base}.html", nom_comp)
    tracer_png(lignes, titre.replace("<br>", "\n"), f"{base}.png", nom_comp)
    print(f"moyennes : avant {pa.mean():.2f} ± {pa.std():.2f}, après {pp.mean():.2f} ± {pp.std():.2f}")
    print(f"→ {base}.csv / .html / .png")
    if not args.sans_affichage:
        webbrowser.open(Path(f"{base}.html").resolve().as_uri())
    # résumé machine-lisible pour d'autres scripts
    with open(f"{base}.json", "w", encoding="utf-8") as fichier:
        json.dump(dict(groupe=args.groupe, psd=args.psd, composante=args.composante, fmin=args.fmin, fmax=args.fmax,
                       evenements=lignes), fichier, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
