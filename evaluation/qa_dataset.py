"""
Dataset de questions de test en francais avec ground truth.
Utilise pour l'evaluation RAGAS de toutes les approches.
"""

QA_TEST_DATASET = [
    {
        "question":     "Quelles sont les principales fonctions reseau du coeur 5G (5GC) ?",
        "ground_truth": (
            "Les principales NFs sont : AMF (gestion acces/mobilite), SMF (gestion sessions), "
            "UPF (plan utilisateur), PCF (politiques), UDM (donnees abonnes), "
            "AUSF (authentification), NRF (registre/decouverte)."
        ),
        "category": "architecture",
    },
    {
        "question":     "Comment l'authentification 5G-AKA protege-t-elle l'identite de l'abonne ?",
        "ground_truth": (
            "Via SUCI : le SUPI est chiffre avec la cle publique du reseau home (ECIES) avant "
            "transmission, empechant les IMSI catchers. Le reseau est aussi authentifie via AUTN."
        ),
        "category": "security",
    },
    {
        "question":     "Quelle est la latence cible du plan utilisateur en URLLC ?",
        "ground_truth": "1 ms pour l'interface radio en URLLC selon les exigences IMT-2020.",
        "category": "kpis",
    },
    {
        "question":     "Qu'est-ce que le S-NSSAI et comment identifie-t-il un slice reseau ?",
        "ground_truth": (
            "S-NSSAI = SST (8 bits, type: 1=eMBB, 2=URLLC, 3=MIoT) + SD optionnel "
            "(24 bits, differenciateur). Identifie de maniere unique un slice reseau."
        ),
        "category": "slicing",
    },
    {
        "question":     "Quelle est la difference entre NSA et SA dans le deploiement 5G ?",
        "ground_truth": (
            "NSA = radio NR + coeur 4G EPC (Option 3x, EN-DC). "
            "SA = radio NR + coeur 5GC complet (Option 2), permettant toutes les fonctionnalites 5G."
        ),
        "category": "deployment",
    },
    {
        "question":     "Comment le MEC reduit-il la latence dans les applications 5G ?",
        "ground_truth": (
            "Le MEC co-localise le calcul avec le gNB via UPF peripherique, "
            "reduisant la latence de 26-104ms (cloud central) a 2-10ms."
        ),
        "category": "edge",
    },
    {
        "question":     "Quels sont les avantages du Massive MIMO en 5G ?",
        "ground_truth": (
            "Gain d'antenne ~18 dB (64 elements), beamforming spatial, "
            "MU-MIMO (transmission simultanee multi-UE), capacite 3-5x superieure a la 4G."
        ),
        "category": "radio",
    },
    {
        "question":     "Quel est le role du RIC dans l'architecture O-RAN ?",
        "ground_truth": (
            "Non-RT RIC (>1s): rApps, entrainement ML, politiques. "
            "Near-RT RIC (10ms-1s): xApps, optimisation temps reel (trafic, HO, energie)."
        ),
        "category": "oran",
    },
    {
        "question":     "Que sont le NB-IoT et l'eMTC, et pour quels cas d'usage ?",
        "ground_truth": (
            "NB-IoT : 180 kHz, 164 dB MCL, 10 ans batterie, pour compteurs/capteurs. "
            "eMTC/LTE-M : 1,4 MHz, supporte la voix, pour wearables/trackers."
        ),
        "category": "iot",
    },
    {
        "question":     "Quelles sont les ambitions de la 6G selon l'ITU-R IMT-2030 ?",
        "ground_truth": (
            "1 Tbps debit pointe, 0,1 ms latence, 99,9999% fiabilite, "
            "10M appareils/km2, IA native, ISAC (sensing + communication), integration NTN."
        ),
        "category": "future",
    },
    {
        "question":     "Expliquez le protocole PFCP entre SMF et UPF.",
        "ground_truth": (
            "PFCP (N4) permet a la SMF d'installer des regles dans l'UPF : "
            "PDR (detection), FAR (action de transfert), QER (QoS), URR (mesure/facturation)."
        ),
        "category": "protocols",
    },
    {
        "question":     "Quelles sont les bandes de frequences utilisees pour la 5G NR ?",
        "ground_truth": (
            "FR1 (sub-6 GHz): n28 (700 MHz), n78 (3.5 GHz), max 100 MHz. "
            "FR2 (mmWave): n258 (26 GHz), n257 (28 GHz), max 400 MHz."
        ),
        "category": "radio",
    },
    {
        "question":     "Comment fonctionne le Handover Conditionnel (CHO) en 5G ?",
        "ground_truth": (
            "Le CHO (Release 16) pre-prepare plusieurs cellules cibles. "
            "L'UE execute le HO autonomement quand les conditions RSRP/RSRQ sont satisfaites, "
            "reduisant les echecs de HO et la latence de bascule."
        ),
        "category": "mobility",
    },
    {
        "question":     "Quel est l'etat du deploiement 5G en Afrique et au Senegal ?",
        "ground_truth": (
            "Deploiement limite : Afrique du Sud, Kenya, Maroc pionniers. "
            "Senegal : pas encore commercial en 2024, consultations ARTP en cours pour l'attribution "
            "du spectre 5G (700 MHz et 3.5 GHz envisages)."
        ),
        "category": "regional",
    },
    {
        "question":     "Quels sont les 5QI et valeurs typiques pour URLLC ?",
        "ground_truth": (
            "5QI=82: 10ms PDB, 10^-4 PER, criticite industrielle. "
            "5QI=83: 10ms PDB, 10^-4 PER, alertes V2X. "
            "5QI=84: 10ms PDB, 10^-5 PER, commande a distance. "
            "Tous garantissent Guaranteed Bit Rate (GBR) avec priorite elevee."
        ),
        "category": "qos",
    },
]
