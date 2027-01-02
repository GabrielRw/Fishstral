# Note Partenaire Fishstral (Francais)

**Intelligence oxygene open source et audit de derive pour bassins truiticoles**

Document destine aux distributeurs aquacoles, integrateurs automates PLC, fournisseurs d'oxygene liquide (LOX) et exploitants de piscicultures.

## Le probleme concret sur une pisciculture

Les raceways a truites fonctionnent avec des marges d'oxygene dissous etroites. Trois difficultes quotidiennes coutent cher en oxygene et en charge mentale :

1. **Gaspillage d'oxygene liquide.** Les relais a seuil fixe et les boucles PID prudentes surinjectent par securite hors des pics de nourrissage ou de chaleur.
2. **Encrassement silencieux des sondes.** Une sonde optique couverte de biofilm derive lentement vers le haut et masque une baisse reelle d'oxygene.
3. **Fausses alertes operationnelles.** Les sorties d'eau matinales pour nettoyage ou les microcoupures declenchent des appels inutiles et reduisent la confiance envers les alarmes critiques.

## Offre sans risque : pilote fantome de 60 jours en lecture seule

Fishstral se place a cote de vos equipements existants (OxyGuard, automate PLC, electrovannes LOX d'urgence) en **mode fantome strictement en lecture seule**.

* Aucune ecriture sur les vannes, relais ou bobines d'alarme (`read_only=True` verifie dans le code et trace dans le journal d'audit).
* Passerelle legere en bibliotheque standard Python (`src/edge/shadow_gateway.py`), livree avec Docker Compose.
* Bilan factuel apres 60 jours comparant vos alarmes et consommations LOX aux alertes de derive par sonde virtuelle et previsions d'oxygene.

## Resultats verifies et limites honnetes

Tous les chiffres ci dessous proviennent d'experiences reproductibles sur donnees publiques reelles ou de simulations clairement etiquettees.

| Experience | Type de validation | Resultat verifie | Limite honnete |
| --- | --- | --- | --- |
| `EXP-004` Rejeu declenchement proactif | Rejeu historique hors ligne | `38,5%` mediane (`100%` `q10` brut a `7,77` fausses alertes/jour) sur Preore 20 min | Pas de commande reelle de vanne ; rampe fixe de 20 min supposee |
| `EXP-014` Superviseur de securite 3 couches | Rejeu historique hors ligne | `16/16` episodes de defaut isoles ; `6/6` chutes critiques test captees a `0` tick ; `0,51` contre `1,16` appels/jour | Les `8` chutes archivees ont eu lieu entre `08:00` et `11:40 UTC` lors de releves de sonde |
| `EXP-015` Verrouillage PLC hybride | Emulation materielle hors ligne | `20/20` scenarios deterministes reussis (`2oo2`, `1oo2`, `2oo3_hybrid`) ; `0,0012 ms/tick` en moyenne | Valide en Python stdlib, pas encore cable sur un automate en ferme |
| `EXP-016` Troisieme sonde virtuelle | Archive reelle plus derives injectees | EKF ancre preserve `99,5%` d'une derive lente (contre `13,2%` non ancre) ; `7/10` profils detectes | MAE test propre `1,0481 mg/L` ; une sonde seule ne distingue pas nettoyage et arret pompe |
| `EXP-017` MPC conformel contre PID | Simulation boucle fermee | `6,04%` (sonde unique) et `6,92%` (`2oo3`) de LOX economise contre PID regle ; `28,31%` en encrassement negatif ; `88,8%` de minutes d'alerte en moins en encrassement positif | Estimation de simulation ; `industrial_pid_ff` garde un RMSE nominal plus serre (`0,3778` contre `0,4012 mg/L`) |
| `EXP-018` Validation externe | Donnees externes reelles plus audit | `13 295` lignes reelles conservees ; `3` jeux publics sur `5` rejetes ; `+8,89%` a `+12,36%` de prise alimentaire a fort O2 (`p = 0,00115`) | Derriere la persistance a `24 h` lors d'un changement de consigne non annonce (Essai B) |

Nous ne promettons jamais `99%` de securite autonome ni `0` fausse alarme a partir d'archives hors ligne uniquement.

## Economies annuelles LOX illustratives (estimations de simulation)

Le tableau applique les taux **de simulation** `EXP-017` (`6,04%` conservateur sonde unique, `6,92%` `2oo3` nominal, `28,31%` pendant un episode de derive). **Ce sont des estimations de simulation a verifier sur site pendant un pilote fantome de 60 jours en lecture seule.**

| Depense LOX annuelle (EUR) | Conservateur `6,04%` (EUR/an) | `2oo3` Nominal `6,92%` (EUR/an) | Potentiel derive `28,31%` (EUR/an) |
| --- | --- | --- | --- |
| `20 000` | `1 208` | `1 384` | `5 662` |
| `50 000` | `3 020` | `3 460` | `14 155` |
| `100 000` | `6 040` | `6 920` | `28 310` |

## Compatibilite materielle

* **Protocoles :** Modbus RTU sur RS485 (`9600` bauds `8N1`) et miroirs Modbus TCP en lecture seule.
* **Sondes :** Yosemitech Y504-A, sondes optiques RS485 generiques et registres miroirs `%IW` issus d'OxyGuard ou de transmetteurs 4 a 20 mA.
* **Automates :** OpenPLC, Siemens S7 (TIA Portal SCL), Codesys et passerelles industrielles Linux avec Docker.
* **Licence :** Apache License 2.0 (libre a auditer, adapter et integrer).

## Etape suivante

Demander un pilote fantome de 60 jours ou un echange partenaire :
[https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml](https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml)

Ressources techniques : [Guide d'integration PLC](integration_guide.md) | [Demo interactive](https://gabrielrw.github.io/Fishstral/) | [English version](partner_brief_en.md)
