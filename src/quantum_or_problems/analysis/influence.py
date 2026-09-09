import matplotlib.pyplot as plt
import numpy as np
import pyfwht as fwht
from tqdm import tqdm

from quantum_or_problems.problems.travelling_salesman.encodings import (
    GrayTrotterEncoding,
    GroupEncoding,
    LehmerEncoding,
    MillerEncoding,
    OneHotEncoding,
    TruncatedGroupEncoding,
)
from quantum_or_problems.problems.travelling_salesman.problem import TSPProblem


def analyze_function(encoding, n_cities, problem):
    """influences locales, poids de Fourier, influence totale"""
    num_q = encoding.num_qubits(n_cities)
    evaluations = np.zeros(2**num_q)
    for k in range(2**num_q):
        x_str = f"{k:0{num_q}b}"
        decoded = encoding.decode(x_str, n_cities)
        evaluations[k] = problem.cost(decoded)

    # centrage, donc -moyenne
    # evaluations -= np.mean(evaluations)
    fourier_coeffs = fwht.fwht(evaluations) / (2**num_q)

    influences = np.zeros(num_q)
    poids_par_taille = np.zeros(num_q + 1)

    for k, coef in enumerate(fourier_coeffs):
        coef_carre = coef**2
        taille_S = k.bit_count()
        poids_par_taille[taille_S] += coef_carre

        for i in range(num_q):
            if k & (1 << i):
                influences[i] += coef_carre

    influence_totale = sum(d * poids_par_taille[d] for d in range(num_q + 1))

    # poids normalisé par somme des poidss
    variance_totale = np.sum(poids_par_taille[1:])
    if variance_totale > 0:
        poids_normalises = poids_par_taille / variance_totale
    else:
        poids_normalises = poids_par_taille

    return influences, poids_normalises, influence_totale


if __name__ == "__main__":
    encodings = {
        # "OneHot": OneHotEncoding(),
        "Miller": MillerEncoding(),
        "Lehmer": LehmerEncoding(),
        "Gray-Trotter": GrayTrotterEncoding(),
        "Group": GroupEncoding(8),
        "Truncated": TruncatedGroupEncoding(8),
    }

    n_valeurs = [8]  # range(5, 10)
    n_instances = 10
    n_pour_details = max(n_valeurs)
    base_seed = 0

    historique_influence_totale = {name: [] for name in encodings}
    details_locale = {name: None for name in encodings}
    details_poids = {name: None for name in encodings}

    total_iterations = len(n_valeurs) * n_instances * len(encodings)

    print(
        f"Calcul en cours pour n_cities allant de {min(n_valeurs)} à {max(n_valeurs)}"
    )
    print(f"Nombre d'instances par taille : {n_instances}\n")

    with tqdm(
        total=total_iterations, desc="Analyse des encodages", unit="calc"
    ) as pbar:
        for n_cities in n_valeurs:
            sum_inf_totale = {name: 0.0 for name in encodings}
            sum_inf_locale = {
                name: np.zeros(enc.num_qubits(n_cities))
                for name, enc in encodings.items()
            }
            sum_poids = {
                name: np.zeros(enc.num_qubits(n_cities) + 1)
                for name, enc in encodings.items()
            }

            for instance_idx in range(n_instances):
                current_seed = base_seed + (n_cities * 100) + instance_idx

                problem = TSPProblem.generate_instance(
                    n_cities=n_cities,
                    encoding=LehmerEncoding,
                    seed=current_seed,
                )

                for name, enc in encodings.items():
                    inf_locale, poids, inf_totale = analyze_function(
                        enc, n_cities, problem
                    )
                    sum_inf_totale[name] += inf_totale
                    sum_inf_locale[name] += inf_locale
                    sum_poids[name] += poids

                    pbar.update(1)

            for name, enc in encodings.items():
                avg_inf_totale = sum_inf_totale[name] / n_instances
                avg_inf_locale = sum_inf_locale[name] / n_instances
                avg_poids = sum_poids[name] / n_instances

                historique_influence_totale[name].append(avg_inf_totale)

                if n_cities == n_pour_details:
                    details_locale[name] = avg_inf_locale
                    details_poids[name] = avg_poids

    print("\n\n" + "=" * 50)
    print(f" RÉSULTATS POUR {n_pour_details} VILLES")
    print("=" * 50)

    for name, enc in encodings.items():
        num_q = enc.num_qubits(n_pour_details)
        avg_inf_locale = details_locale[name]
        avg_poids = details_poids[name]

        print(f"\n--- Encodage : {name} (qubits={num_q}) ---")

        for d in range(num_q + 1):
            if avg_poids[d] > 1e-6:
                print(
                    f"Poids de Fourier W_{d} (taille |S|={d}) : {avg_poids[d] * 100:.2f} %"
                )

        influence_total_inf = sum(avg_inf_locale)
        # Puisque les poids sont normalisés, cette somme donne exactement le fameux "mu" !
        mu_centre_gravite = sum(d * avg_poids[d] for d in range(num_q + 1))

        print(f"Influence totale absolue I[f] : {influence_total_inf:.4f}")
        print(f"Degré moyen pondéré (mu)      : {mu_centre_gravite:.4f}")

    # Graphiques
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#98FF98", "#FF6F61", "#800020"]
    color_map = {
        name: colors[i % len(colors)] for i, name in enumerate(encodings.keys())
    }

    # influence totale
    for name, valeurs in historique_influence_totale.items():
        axes[0].plot(n_valeurs, valeurs, marker="o", color=color_map[name], label=name)
    axes[0].set_title(r"Influence Globale moyenne en fonction de $n$")
    axes[0].set_xlabel("Nombre de villes ($n$)")
    axes[0].set_ylabel("Influence Totale")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    max_q = max(enc.num_qubits(n_pour_details) for enc in encodings.values())
    width = 0.8 / len(encodings)

    # influence locale
    x_loc = np.arange(max_q)
    for idx, name in enumerate(encodings.keys()):
        loc_data = np.pad(details_locale[name], (0, max_q - len(details_locale[name])))
        offset = (idx - len(encodings) / 2 + 0.5) * width
        axes[1].bar(x_loc + offset, loc_data, width, color=color_map[name], label=name)

    axes[1].set_title(f"Influence Locale moyenne ({n_pour_details} villes)")
    axes[1].set_xlabel("Bit ($i$)")
    axes[1].set_ylabel(r"Influence locale $I_i[f]$")
    axes[1].set_xticks(x_loc)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)

    x_deg = np.arange(max_q + 1)
    for idx, name in enumerate(encodings.keys()):
        poids_data = np.pad(
            details_poids[name], (0, (max_q + 1) - len(details_poids[name]))
        )
        offset = (idx - len(encodings) / 2 + 0.5) * width
        axes[2].bar(
            x_deg + offset, poids_data, width, color=color_map[name], label=name
        )

    # poids sprectraux
    axes[2].set_title(f"Distribution des poids spectraux ({n_pour_details} villes)")
    axes[2].set_xlabel(r"Degré du monôme (|S|)$)")
    axes[2].set_ylabel("Fraction de l'influence")
    axes[2].set_xticks(x_deg)
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    axes[2].grid(axis="y", linestyle="--", alpha=0.6)

    plt.tight_layout()

    nom_fichier = "./img/analyse_influence.png"
    plt.savefig(nom_fichier, dpi=300, bbox_inches="tight")
    print(f"\n Sauvegardé dans : {nom_fichier}")
