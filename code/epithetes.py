import spacy

class TokenInfo:
    def __init__(self, token: str, start: int, end: int, sent_num: int, token_num: int):
        self.token = token
        self.start = start
        self.end = end
        self.sent_num = sent_num
        self.token_num = token_num
        self.is_epithete: bool = False
        
    def to_tsv_line(self) -> str:
        token_id = f"{self.sent_num}-{self.token_num}"
        
        if self.is_epithete:
            # On utilise le tag général EPITHETE
            epithete_marker, epithete_value = "*", "EPITHETE"
        else:
            epithete_marker, epithete_value = "_", "_"
            
        # Format WebAnno TSV 3.3 pour les épithètes (5 colonnes + tabulation finale)
        return f"{token_id}\t{self.start}-{self.end}\t{self.token}\t{epithete_marker}\t{epithete_value}\t"

class WebannoTSVWriter:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.sentences = [] # Stockage des phrases (texte_complet, liste_des_tokens)
    
    def write(self):
        with open(self.output_path, 'w', encoding='utf-8') as f:
            # En-têtes obligatoires pour WebAnno
            f.write("#FORMAT=WebAnno TSV 3.3\n")
            f.write("#T_SP=webanno.custom.Epithete|identifier|value\n\n")
            
            for sent_text, tokens in self.sentences:
                # Écriture du texte de la phrase
                f.write(f"#Text={sent_text}\n")
                
                # Écriture de chaque token
                for token in tokens:
                    f.write(token.to_tsv_line() + "\n")
                
                # Ligne vide entre les phrases pour la compatibilité
                f.write("\n")

def process_epithetes(input_file: str, output_file: str):
    print("Chargement du modèle spaCy...")
    nlp = spacy.load("fr_dep_news_trf")
    
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()

    print("Analyse des épithètes...")
    doc = nlp(text)
    writer = WebannoTSVWriter(output_file)
    
    for sent_index, sent in enumerate(doc.sents, 1):
        # Nettoyage du texte de la phrase pour la balise #Text
        sent_text = sent.text.strip().replace("\n", " ")
        if not sent_text:
            continue
            
        sent_tokens = []
        token_index = 1
        
        for token in sent:
            # On ignore les espaces et les sauts de ligne
            if not token.text.strip():
                continue
                
            # token.idx correspond à l'offset absolu global depuis le début du document
            t_info = TokenInfo(token.text, token.idx, token.idx + len(token.text), sent_index, token_index)
            
            # Détection des épithètes avec spaCy
            if token.pos_ == "ADJ" and token.dep_ == "amod":
                if token.head.pos_ in ["NOUN", "PROPN", "PRON"]:
                    t_info.is_epithete = True
            
            sent_tokens.append(t_info)
            token_index += 1
            
        # Ajout de la phrase et de ses tokens au writer
        writer.sentences.append((sent_text, sent_tokens))

    writer.write()
    print(f"Fichier sauvegardé au format WebAnno TSV 3.3 : {output_file}")

if __name__ == "__main__":
    process_epithetes("Corpus.txt", "output_epithetes.tsv")