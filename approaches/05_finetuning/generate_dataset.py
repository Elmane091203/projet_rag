"""
Phase 5 — Genere le dataset d'entrainement pour le fine-tuning.
Format Alpaca : instruction / input / output / text.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import BASE_DIR

OUTPUT_PATH = str(BASE_DIR / "data" / "finetuning_dataset.json")

QA_PAIRS_FR = [
    {
        "instruction": "Explique ce qu'est le reseau coeur 5G (5GC) et ses principales fonctions reseau.",
        "output": (
            "Le reseau coeur 5G (5GC) est l'infrastructure de controle et de gestion du reseau 5G. "
            "Il adopte une architecture orientee services (SBA). Les principales fonctions reseau sont : "
            "l'AMF (gestion des acces et de la mobilite), la SMF (gestion des sessions PDU), "
            "l'UPF (plan utilisateur, routage des paquets), la PCF (politiques de controle), "
            "l'UDM (donnees abonnes), l'AUSF (authentification) et la NRF (decouverte des services). "
            "Le 5GC separe le plan controle du plan utilisateur, permettant une mise a l'echelle independante."
        ),
    },
    {
        "instruction": "Qu'est-ce que le network slicing en 5G et comment est-il identifie ?",
        "output": (
            "Le network slicing est la capacite de creer plusieurs reseaux logiques independants sur une "
            "infrastructure physique partagee. Chaque slice est identifiee par un S-NSSAI (Single Network "
            "Slice Selection Assistance Information) compose de : SST (Slice/Service Type, 8 bits) qui "
            "definit le type (1=eMBB, 2=URLLC, 3=MIoT) et SD (Slice Differentiator, 24 bits optionnel). "
            "Les trois types principaux sont : eMBB pour le haut debit, URLLC pour les applications "
            "critiques a faible latence, et mMTC pour l'IoT massif."
        ),
    },
    {
        "instruction": "Decris le processus d'authentification 5G-AKA etape par etape.",
        "output": (
            "Le 5G-AKA (Authentication and Key Agreement) se deroule ainsi : "
            "(1) L'UE envoie son SUCI (identifiant chiffre) a l'AMF. "
            "(2) L'AMF contacte l'AUSF qui consulte l'UDM. "
            "(3) L'UDM dechiffre le SUCI, recupere le SUPI et genere un vecteur d'authentification. "
            "(4) L'AUSF calcule HXRES* et renvoie RAND et AUTN a l'AMF. "
            "(5) L'AMF envoie le challenge a l'UE. "
            "(6) L'UE verifie l'AUTN, calcule RES* et repond. "
            "(7) L'AMF verifie HRES* localement. "
            "(8) L'AUSF verifie RES* et envoie KSEAF a l'AMF. "
            "La hierarchie des cles est : KAUSF -> KSEAF -> KAMF -> KgNB -> cles RRC et UP."
        ),
    },
    {
        "instruction": "Quelle est la difference entre le deploiement NSA et SA en 5G ?",
        "output": (
            "Le NSA (Non-Standalone, Option 3x) utilise la radio 5G NR avec le coeur 4G EPC, "
            "via la technologie EN-DC (dual connectivity LTE+NR). L'eNB LTE sert d'ancre de controle "
            "et le gNB NR apporte la capacite supplementaire. Avantages : deploiement rapide, "
            "reutilisation de l'infrastructure 4G. Limitations : impossibilite d'exploiter les "
            "fonctionnalites 5GC comme le slicing et l'URLLC avance. "
            "Le SA (Standalone, Option 2) deploie la radio NR avec le 5GC complet, debloquant "
            "toutes les fonctionnalites 5G : slicing natif, URLLC 1ms, edge computing."
        ),
    },
    {
        "instruction": "Explique le role de la fonction UPF dans l'architecture 5G.",
        "output": (
            "L'UPF (User Plane Function) est l'unique noeud du plan utilisateur dans le 5GC. "
            "Ses fonctions principales sont : le routage et la redirection des paquets PDU, "
            "l'application des regles QoS (debit garanti, priorite), la mesure du trafic et le "
            "reporting, le tamponnage des donnees descendantes pour les UE en veille, et la "
            "notification de donnees descendantes. L'UPF est controle par la SMF via le protocole "
            "PFCP (N4 interface) avec des regles PDR (detection), FAR (action), QER (QoS), URR (mesure)."
        ),
    },
    {
        "instruction": "Qu'est-ce que le Massive MIMO et quels sont ses avantages en 5G ?",
        "output": (
            "Le Massive MIMO utilise de grands reseaux d'antennes (32 a 128 elements actifs) a la "
            "station de base 5G. Les avantages principaux sont : (1) Gain d'antenne : environ 18 dB "
            "pour un reseau de 64 elements. (2) Beamforming : concentration de l'energie vers chaque "
            "UE specifique, reduisant les interferences. (3) MU-MIMO : transmission simultanee vers "
            "plusieurs UE sur les memes ressources frequentielles via la separation spatiale. "
            "(4) Reciprocite TDD : le canal montant sonde via SRS sert a calculer la pre-compensation "
            "descendante. Gain de capacite de 3 a 5x en milieu urbain par rapport a la 4G."
        ),
    },
    {
        "instruction": "Decris les types de handover en 5G et leurs procedures.",
        "output": (
            "En 5G, il existe trois types principaux de handover : "
            "(1) Handover base sur Xn (intra-AMF) : le gNB source contacte directement le gNB cible "
            "via l'interface Xn, transferant le contexte UE. L'AMF est notifiee seulement pour la "
            "mise a jour du chemin N2. "
            "(2) Handover base sur N2 (inter-AMF) : utilise quand il n'y a pas d'interface Xn ou "
            "quand le UE change d'AMF. Implique un transfert de contexte entre AMF via "
            "Namf_Communication. "
            "(3) Handover conditionnel (CHO, Release 16) : l'UE stocke des configurations pour "
            "plusieurs cellules cibles et execute le HO de maniere autonome quand la condition est "
            "remplie, reduisant les echecs de HO."
        ),
    },
    {
        "instruction": "Quels sont les principaux indicateurs de performance (KPIs) de la 5G selon l'ITU-R ?",
        "output": (
            "Les KPIs IMT-2020 de l'ITU-R sont : Debit de pointe : 20 Gbps en DL, 10 Gbps en UL. "
            "Debit utilisateur experimente : 100 Mbps DL, 50 Mbps UL. "
            "Latence du plan utilisateur : 4 ms (eMBB), 1 ms (URLLC). "
            "Fiabilite : 99,999% pour URLLC. "
            "Densite de connexions : 1 million d'appareils/km2. "
            "Efficacite spectrale DL : 30 bps/Hz en pointe, 7,8 bps/Hz en moyenne. "
            "Mobilite : jusqu'a 500 km/h."
        ),
    },
    {
        "instruction": "Qu'est-ce que l'O-RAN et en quoi differe-t-il du RAN traditionnel ?",
        "output": (
            "L'O-RAN (Open RAN), defini par l'O-RAN Alliance, decompose le noeud de base 5G "
            "traditionnel en composants ouverts et interoperables : O-RU (couche physique basse), "
            "O-DU (MAC/RLC/PHY haute), O-CU-CP (plan controle RRC) et O-CU-UP (plan utilisateur PDCP). "
            "L'innovation majeure est le RIC (RAN Intelligent Controller) : le Non-RT RIC (>1s) heberge "
            "des rApps pour l'entrainement ML et la gestion de politiques, le Near-RT RIC (10ms-1s) "
            "heberge des xApps pour l'optimisation en temps quasi-reel. "
            "Contrairement au RAN proprietaire, l'O-RAN permet l'interoperabilite multi-fournisseurs."
        ),
    },
    {
        "instruction": "Comment fonctionne le MEC (Multi-access Edge Computing) avec la 5G ?",
        "output": (
            "Le MEC (defini par ETSI) deplace la puissance de calcul a la peripherie du reseau 5G, "
            "co-localise avec le gNB ou un point d'agregation. L'integration avec le 5GC se fait via : "
            "(1) LADN (Local Area Data Network) : une PDU Session n'est accessible que dans une zone "
            "geographique definie, avec un UPF ancre a la peripherie. "
            "(2) ULCL (Uplink Classifier UPF) : l'UPF redirige certains flux vers le serveur MEC local "
            "selon des regles de trafic definies par la SMF. "
            "Le MEC reduit la latence de 26-104ms (cloud central) a 2-10ms."
        ),
    },
    {
        "instruction": "Qu'est-ce que le PFCP et comment est-il utilise entre la SMF et l'UPF ?",
        "output": (
            "Le PFCP (Packet Forwarding Control Protocol) est le protocole de l'interface N4 entre "
            "la SMF (plan controle) et l'UPF (plan utilisateur). La SMF installe des regles dans l'UPF : "
            "PDR (Packet Detection Rule) : identifie les paquets par SDF (Service Data Flow). "
            "FAR (Forwarding Action Rule) : indique comment transferer les paquets (redirection, drop). "
            "QER (QoS Enforcement Rule) : applique les politiques de debit garanti et priorite. "
            "URR (Usage Reporting Rule) : mesure le volume/duree pour la facturation. "
            "PFCP utilise UDP/8805 et supporte les sessions PFCP pour chaque PDU Session."
        ),
    },
    {
        "instruction": "Quelles sont les bandes de frequences utilisees pour la 5G NR ?",
        "output": (
            "La 5G NR utilise deux plages de frequences : "
            "FR1 (sub-6 GHz, 410 MHz - 7125 MHz) : bandes principales n1 (2.1 GHz), n3 (1.8 GHz), "
            "n28 (700 MHz, couverture rurale), n41 (2.5 GHz), n77/n78 (3.5 GHz, bande principale 5G). "
            "Largeur de bande max par porteuse : 100 MHz. "
            "FR2 (mmWave, 24.25 GHz - 52.6 GHz) : bandes n257 (28 GHz), n258 (26 GHz), n260 (39 GHz). "
            "Largeur de bande max par porteuse : 400 MHz. "
            "FR1 offre une meilleure couverture, FR2 offre un debit tres eleve en zone dense."
        ),
    },
    {
        "instruction": "Quelles sont les ambitions de la 6G selon l'ITU-R IMT-2030 ?",
        "output": (
            "Les objectifs IMT-2030 (6G) selon l'ITU-R sont : "
            "Debit de pointe : 1 Tbps (50x la 5G). "
            "Latence : 0,1 ms (10x mieux que la 5G URLLC). "
            "Fiabilite : 99,9999% (six neufs). "
            "Densite de connexions : 10 millions d'appareils/km2. "
            "Nouvelles capacites : IA native dans tous les composants reseau, "
            "ISAC (Integrated Sensing and Communication), integration NTN (satellites LEO), "
            "durabilite energetique (efficacite energetique 100x meilleure), "
            "immersion (XR, holographie). Standardisation prevue pour 2030."
        ),
    },
    {
        "instruction": "Comment le handover conditionnel (CHO) ameliore-t-il la mobilite en 5G ?",
        "output": (
            "Le Handover Conditionnel (CHO, Conditional Handover, Release 16) ameliore la mobilite "
            "en pre-preparant plusieurs cellules cibles simultanement. "
            "Procedure : (1) Le gNB source envoie des configurations de HO pour plusieurs candidats "
            "cibles a l'UE via RRC. (2) L'UE mesure en continu et stocke les configurations. "
            "(3) Des que les conditions de declenchement sont satisfaites (seuil RSRP/RSRQ), l'UE "
            "execute autonomement le HO vers la meilleure cellule cible. "
            "Avantages : reduction des echecs de HO (interruptions radio evitees), latence plus faible "
            "car la preparation est faite a l'avance, particulierement utile a haute vitesse (trains, V2X)."
        ),
    },
    {
        "instruction": "Quel est l'etat du deploiement 5G en Afrique et au Senegal ?",
        "output": (
            "Le deploiement 5G en Afrique est en phase preliminaire en 2024. "
            "Quelques pays pionniers : Afrique du Sud (MTN, Vodacom depuis 2020), Kenya, Nigeria, "
            "Egypte et Maroc ont lance des pilotes ou des deploiements commerciaux limites. "
            "Au Senegal, la 5G n'est pas encore deployee commercialement. L'ARTP a lance des "
            "consultations pour l'attribution du spectre 5G (bandes 700 MHz et 3.5 GHz envisagees). "
            "Les operateurs (Orange Senegal, Free Senegal) se preparent au deploiement. "
            "Les defis regionaux incluent : cout des infrastructures, disponibilite du spectre, "
            "maturite des ecosystemes d'equipementiers locaux et faible penetration des terminaux 5G."
        ),
    },
]


def generate_dataset(output_path: str = OUTPUT_PATH) -> list:
    dataset = []
    for pair in QA_PAIRS_FR:
        dataset.append({
            "instruction": pair["instruction"],
            "input":       "",
            "output":      pair["output"],
            "text": (
                f"### Instruction:\n{pair['instruction']}\n\n"
                f"### Response:\n{pair['output']}"
            ),
        })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"Dataset genere : {len(dataset)} paires Q/A -> {output_path}")
    return dataset


if __name__ == "__main__":
    generate_dataset()
