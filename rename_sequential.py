import os

def rename_to_sequential(directory, prefix="empilhadeira_"):
    # Lista os arquivos atuais
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    
    # Ordenar os arquivos atuais (que são aleatórios/UUID) apenas para ter uma lista definida
    # O embaralhamento já foi feito no passo anterior, então a ordem "natural" aqui já é aleatória
    files.sort()
    
    print(f"Renomeando {len(files)} arquivos em {directory} para o padrão sequencial...")
    
    for i, filename in enumerate(files):
        old_path = os.path.join(directory, filename)
        extension = os.path.splitext(filename)[1]
        
        # Cria o novo nome: empilhadeira_0000.jpg, empilhadeira_0001.jpg, etc.
        new_name = f"{prefix}{i:04d}{extension}"
        new_path = os.path.join(directory, new_name)
        
        os.rename(old_path, new_path)
    
    print("Renomeação sequencial concluída.")

if __name__ == "__main__":
    target_dir = os.path.join("src", "images", "train")
    rename_to_sequential(target_dir)
