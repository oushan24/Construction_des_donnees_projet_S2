import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore') # Désactiver les avertissements inutiles

def extract_auto_spans(filepath):
    """
    Extrait les annotations automatiques sous forme de liste: (start_char, end_char, tag)
    """
    spans = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip(): continue
            parts = line.split('\t')
            if len(parts) >= 5:
                offset = parts[1]
                tag = parts[4].strip()
                # Ignorer les tags vides
                if tag not in ['_', '*', 'O']:
                    # Nettoyer les tags des IDs, par exemple PER[24] -> PER
                    tag = tag.split('[')[0].split('|')[0]
                    try:
                        start, end = map(int, offset.split('-'))
                        spans.append((start, end, tag))
                    except ValueError:
                        pass
    return spans

def evaluate_annotations(man_file, auto_file, is_epithet=False):
    auto_spans = extract_auto_spans(auto_file)
    
    y_true = []
    y_pred = []
    
    # Listes pour l'évaluation binaire (uniquement pour les épithètes)
    y_true_bin = []
    y_pred_bin = []
    
    with open(man_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip(): continue
            parts = line.split('\t')
            if len(parts) >= 5:
                offset = parts[1]
                tag_m = parts[4].strip()
                
                # Nettoyage du tag manuel (WebAnno peut mettre '*' pour les tags vides ou incomplets)
                if tag_m == '_' or tag_m == '*' or ' *[' in tag_m or tag_m.startswith('*'):
                    tag_m = 'O'
                else:
                    tag_m = tag_m.split('[')[0].split('|')[0]
                
                try:
                    start_m, end_m = map(int, offset.split('-'))
                except ValueError:
                    continue
                
                y_true.append(tag_m)
                if is_epithet:
                    y_true_bin.append('O' if tag_m == 'O' else 'EPITHETE')
                
                # Vérifier le chevauchement (overlap) des caractères avec la balise automatique
                tag_a = 'O'
                for (start_a, end_a, t_a) in auto_spans:
                    # Si les positions des caractères se chevauchent, c'est le même mot
                    if max(start_m, start_a) < min(end_m, end_a):
                        tag_a = t_a
                        break
                
                y_pred.append(tag_a)
                if is_epithet:
                    y_pred_bin.append('EPITHETE' if tag_a != 'O' else 'O')

    # ==========================================
    # AFFICHAGE DES RÉSULTATS (en français pour le rapport)
    # ==========================================
    if is_epithet:
        print("=== ÉVALUATION DES ÉPITHÈTES ===")
        print("\n1. Détection binaire (Toutes catégories confondues vs EPITHETE)")
        print(classification_report(y_true_bin, y_pred_bin, labels=['EPITHETE']))
        
        print("\n2. Matrice de confusion détaillée (Comment l'outil voit vos sous-catégories)")
        unique_tags = list(set(y_true + y_pred) - {'O'})
        cm = confusion_matrix(y_true, y_pred, labels=unique_tags)
        cm_df = pd.DataFrame(cm, index=[f"Manuel {t}" for t in unique_tags], columns=[f"Auto {t}" for t in unique_tags])
        print(cm_df)
    else:
        print("=== ÉVALUATION NER ===")
        unique_tags = list(set(y_true + y_pred) - {'O'})
        print("\nRapport de classification:")
        print(classification_report(y_true, y_pred, labels=unique_tags))
        
        print("\nMatrice de confusion:")
        cm = confusion_matrix(y_true, y_pred, labels=unique_tags)
        cm_df = pd.DataFrame(cm, index=[f"Manuel {t}" for t in unique_tags], columns=[f"Auto {t}" for t in unique_tags])
        print(cm_df)

# Lancer l'évaluation
# Assurez-vous que les fichiers se trouvent dans le même dossier que le script
evaluate_annotations('epit_man.tsv', 'epit_auto.tsv', is_epithet=True)
print("\n" + "="*50 + "\n")
evaluate_annotations('NER_man.tsv', 'NER_auto.tsv', is_epithet=False) 