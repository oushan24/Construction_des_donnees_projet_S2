import re
from gliner import GLiNER

# 1. Chargement du modèle
model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")

# 2. Lecture du texte
with open("Corpus.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()

labels = ["Personnage", "Créature", "Lieu"]

# 3. Mapping des classes pour correspondre à l'annotation manuelle
label_map = {
    "Personnage": "PER",
    "Créature": "CRE",
    "Lieu": "LOC"
}

print("Début de l'analyse du texte...\n" + "-"*30)

# Compteurs globaux
global_offset = 0
sentence_idx = 1
entity_id_counter = 1

# 4. Traitement du texte et écriture au format WebAnno TSV 3.3
with open("output_ner.tsv", "w", encoding="utf-8") as out_file:
    # En-têtes obligatoires pour WebAnno
    out_file.write("#FORMAT=WebAnno TSV 3.3\n")
    out_file.write("#T_SP=de.tudarmstadt.ukp.dkpro.core.api.ner.type.NamedEntity|identifier|value\n\n")
    
    for line in lines:
        line_len = len(line)
        text = line.strip()
        
        # On ignore les lignes vides, mais on compte leur longueur dans le décalage global (offset)
        if not text:
            global_offset += line_len
            continue
            
        out_file.write(f"#Text={text}\n")
        
        # Extraction des entités avec GLiNER
        entities = model.predict_entities(text, labels, threshold=0.5)
        
        # Tokenisation
        tokens = []
        for match in re.finditer(r"\w+(?:['’-]\w+)*|[^\w\s]", text):
            tokens.append((match.start(), match.end(), match.group()))
            
        # Préparation des entités (calcul des intersections avec les tokens et attribution d'un ID)
        for ent in entities:
            ent['token_count'] = 0
            ent['mapped_label'] = label_map.get(ent['label'], ent['label'])
            
            for t_start, t_end, t_text in tokens:
                # Vérification de l'intersection entre le token et l'entité prédite
                if max(t_start, ent['start']) < min(t_end, ent['end']):
                    ent['token_count'] += 1
            
            # WebAnno nécessite un ID unique (par ex. *[1]) pour les entités multi-mots
            if ent['token_count'] > 1:
                ent['id'] = entity_id_counter
                entity_id_counter += 1
                
        # Parcours des tokens et écriture dans le fichier
        token_idx = 1
        for t_start, t_end, t_text in tokens:
            abs_start = global_offset + t_start
            abs_end = global_offset + t_end
            
            token_entity_id = "_"
            token_label = "_"
            
            # Recherche de l'entité pour le token actuel
            for ent in entities:
                if max(t_start, ent['start']) < min(t_end, ent['end']):
                    # Si l'entité est composée de plusieurs mots, on ajoute l'ID
                    if ent['token_count'] > 1:
                        token_entity_id = f"*[{ent['id']}]"
                        token_label = f"{ent['mapped_label']}[{ent['id']}]"
                    else:
                        token_entity_id = "*"
                        token_label = ent['mapped_label']
                    break
            
            # Écriture de la ligne (attention à la tabulation finale, requise pour WebAnno)
            out_file.write(f"{sentence_idx}-{token_idx}\t{abs_start}-{abs_end}\t{t_text}\t{token_entity_id}\t{token_label}\t\n")
            token_idx += 1
            
        out_file.write("\n") # Ligne vide entre les phrases pour la compatibilité
        sentence_idx += 1
        global_offset += line_len

print("Analyse terminée. Les résultats sont sauvegardés au format WebAnno TSV 3.3 dans le fichier 'output_ner.tsv'.")