import os
import random
import uuid

def shuffle_images(directory):
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    print(f"Encontrados {len(files)} arquivos em {directory}")
    
    # Embaralha a lista de arquivos para garantir aleatoriedade no processo
    random.shuffle(files)
    
    for filename in files:
        old_path = os.path.join(directory, filename)
        extension = os.path.splitext(filename)[1]
        
        # Gera um nome único aleatório
        new_name = str(uuid.uuid4())[:8] + extension
        new_path = os.path.join(directory, new_name)
        
        # Garante que não sobrescreva um arquivo existente por coincidência (improvável com UUID)
        while os.path.exists(new_path):
            new_name = str(uuid.uuid4())[:8] + extension
            new_path = os.path.join(directory, new_name)
            
        os.rename(old_path, new_path)
    
    print("Renomeação concluída com sucesso.")

if __name__ == "__main__":
    target_dir = os.path.join("src", "images", "train")
    shuffle_images(target_dir)
