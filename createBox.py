import cv2
import os
import numpy as np

IMG_DIR = os.path.join("src", "images", "train")
LABEL_DIR = os.path.join("src", "labels", "train")
CHECKPOINT_FILE = "checkpoint_seg.txt"

CLASSES = {
    0: {"name": "empilhadeira", "color": (255, 255, 0)},
    1: {"name": "pessoa",       "color": (0, 255, 0)}
}

os.makedirs(LABEL_DIR, exist_ok=True)

classe_ativa_id = 0
poligono_atual = []
poligonos_da_imagem = []
comando_acao = None
botoes_ui = {}

CANVAS_W = 1280
CANVAS_H = 720
PANEL_H = 100
IMG_AREA_W = CANVAS_W
IMG_AREA_H = CANVAS_H - PANEL_H

zoom_mult = 1.0
pan_x = 0.0
pan_y = 0.0
is_panning = False
last_mouse_x = 0
last_mouse_y = 0

w_base = 0
h_base = 0

def carregar_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r") as f:
                return int(f.read().strip())
        except: return 0
    return 0

def salvar_checkpoint(idx):
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(str(idx))

def desenhar_botao(img, id_botao, x, y, w, h, cor_fundo, texto, cor_texto=(255, 255, 255)):
    global botoes_ui
    botoes_ui[id_botao] = (x, y, x + w, y + h)
    cv2.rectangle(img, (x, y), (x + w, y + h), cor_fundo, -1)
    cor_borda = (min(cor_fundo[0]+30, 255), min(cor_fundo[1]+30, 255), min(cor_fundo[2]+30, 255))
    cv2.rectangle(img, (x, y), (x + w, y + h), cor_borda, 1)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(texto, font, 0.5, 1)
    cx = x + (w - tw) // 2
    cy = y + (h + th) // 2
    cv2.putText(img, texto, (cx, cy), font, 0.5, cor_texto, 1, cv2.LINE_AA)

def aplicar_zoom(novo_zoom, mx, my):
    global zoom_mult, pan_x, pan_y, w_base, h_base
    novo_zoom = max(0.2, min(8.0, novo_zoom))
    if novo_zoom == zoom_mult: return

    w_scaled_old = int(w_base * zoom_mult)
    h_scaled_old = int(h_base * zoom_mult)
    
    px = mx - pan_x
    py = my - pan_y
    rx = px / w_scaled_old if w_scaled_old > 0 else 0
    ry = py / h_scaled_old if h_scaled_old > 0 else 0

    zoom_mult = novo_zoom
    w_scaled_new = int(w_base * zoom_mult)
    h_scaled_new = int(h_base * zoom_mult)

    new_px = rx * w_scaled_new
    new_py = ry * h_scaled_new

    pan_x = mx - new_px
    pan_y = my - new_py

def mouse_callback(event, x, y, flags, param):
    global poligono_atual, poligonos_da_imagem, comando_acao, classe_ativa_id
    global zoom_mult, pan_x, pan_y, is_panning, last_mouse_x, last_mouse_y, w_base, h_base

    if event == cv2.EVENT_LBUTTONDOWN and y <= 65:
        for btn_id, (bx1, by1, bx2, by2) in botoes_ui.items():
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                if btn_id == "zoom_out":
                    aplicar_zoom(round(zoom_mult - 0.2, 1), IMG_AREA_W/2, IMG_AREA_H/2)
                elif btn_id == "zoom_in":
                    aplicar_zoom(round(zoom_mult + 0.2, 1), IMG_AREA_W/2, IMG_AREA_H/2)
                else:
                    comando_acao = btn_id
                return

    if y > PANEL_H:
        my = y - PANEL_H
        mx = x

        if event == cv2.EVENT_MOUSEWHEEL:
            delta = 0.2 if flags > 0 else -0.2
            aplicar_zoom(round(zoom_mult + delta, 1), mx, my)
            return

        if event == cv2.EVENT_MBUTTONDOWN:
            is_panning = True
            last_mouse_x, last_mouse_y = x, y
            return
        
        if event == cv2.EVENT_LBUTTONDOWN:
            w_scaled = int(w_base * zoom_mult)
            h_scaled = int(h_base * zoom_mult)
            nx = (mx - pan_x) / w_scaled if w_scaled > 0 else 0
            ny = (my - pan_y) / h_scaled if h_scaled > 0 else 0

            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                poligono_atual.append((nx, ny))
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(poligono_atual) >= 3:
                poligonos_da_imagem.append({"class_id": classe_ativa_id, "points": poligono_atual})
                poligono_atual = []
                print(f"✅ Objeto ({CLASSES[classe_ativa_id]['name']}) adicionado.")

    if event == cv2.EVENT_MOUSEMOVE:
        if is_panning:
            pan_x += (x - last_mouse_x)
            pan_y += (y - last_mouse_y)
            last_mouse_x, last_mouse_y = x, y

    if event == cv2.EVENT_MBUTTONUP:
        is_panning = False

def carregar_labels(label_path):
    poligonos = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for linha in f.__iter__():
                partes = linha.strip().split()
                if len(partes) < 7: continue
                c_id = int(partes[0])
                coords = [float(x) for x in partes[1:]]
                pts = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
                poligonos.append({"class_id": c_id, "points": pts})
    return poligonos

def salvar_labels(label_path):
    if not poligonos_da_imagem:
        if os.path.exists(label_path): os.remove(label_path)
        return
    with open(label_path, "w") as f:
        for obj in poligonos_da_imagem:
            linha = [f"{nx:.6f} {ny:.6f}" for nx, ny in obj["points"]]
            f.write(f"{obj['class_id']} " + " ".join(linha) + "\n")

def abrir_modal_input(img_base, total):
    input_txt = ""
    cx1, cy1 = (CANVAS_W - 460) // 2, (CANVAS_H - 180) // 2
    cx2, cy2 = cx1 + 460, cy1 + 180
    while True:
        modal = img_base.copy()
        cv2.rectangle(modal, (0, 0), (CANVAS_W, CANVAS_H), (15, 15, 15), -1)
        cv2.addWeighted(img_base, 0.3, modal, 0.7, 0, modal)
        cv2.rectangle(modal, (cx1, cy1), (cx2, cy2), (40, 40, 40), -1)
        cv2.rectangle(modal, (cx1, cy1), (cx2, cy2), (100, 100, 100), 2)
        cv2.putText(modal, f"Ir para (1 a {total})", (cx1 + 30, cy1 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(modal, (cx1 + 30, cy1 + 80), (cx2 - 30, cy1 + 120), (20, 20, 20), -1)
        cv2.putText(modal, input_txt + "|", (cx1 + 45, cy1 + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Bayerl Vision - Labeler Pro", modal)
        
        k = cv2.waitKey(0) & 0xFF
        if k == 13: 
            if input_txt.isdigit() and 1 <= int(input_txt) <= total: return int(input_txt) - 1
            input_txt = ""
        elif k == 27: return None 
        elif k == 8: input_txt = input_txt[:-1] 
        elif chr(k).isdigit() and len(input_txt) < 5: input_txt += chr(k)

def main():
    global poligonos_da_imagem, poligono_atual, comando_acao, classe_ativa_id
    global zoom_mult, pan_x, pan_y, w_base, h_base, botoes_ui

    imagens = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    imagens.sort()
    if not imagens: return

    cv2.namedWindow("Bayerl Vision - Labeler Pro", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Bayerl Vision - Labeler Pro", mouse_callback)
    
    idx = carregar_checkpoint()
    if idx >= len(imagens): idx = 0

    while idx < len(imagens):
        salvar_checkpoint(idx)
        img_name = imagens[idx]
        img_path = os.path.join(IMG_DIR, img_name)
        label_path = os.path.join(LABEL_DIR, f"{os.path.splitext(img_name)[0]}.txt")

        img_orig = cv2.imread(img_path)
        if img_orig is None:
            idx += 1
            continue

        escala = min((IMG_AREA_W - 40) / img_orig.shape[1], (IMG_AREA_H - 40) / img_orig.shape[0])
        w_base = int(img_orig.shape[1] * escala)
        h_base = int(img_orig.shape[0] * escala)
        base_img = cv2.resize(img_orig, (w_base, h_base))

        poligonos_da_imagem = carregar_labels(label_path)
        poligono_atual = []
        comando_acao = None
        zoom_mult = 1.0
        pan_x = (IMG_AREA_W - w_base) // 2
        pan_y = (IMG_AREA_H - h_base) // 2

        while True:
            img_render = np.full((CANVAS_H, CANVAS_W, 3), 20, dtype=np.uint8)
            
            w_scaled = int(w_base * zoom_mult)
            h_scaled = int(h_base * zoom_mult)
            img_scaled = cv2.resize(base_img, (w_scaled, h_scaled))

            img_area = np.full((IMG_AREA_H, IMG_AREA_W, 3), 35, dtype=np.uint8)

            sx1, sy1 = max(0, -int(pan_x)), max(0, -int(pan_y))
            sx2, sy2 = min(w_scaled, IMG_AREA_W - int(pan_x)), min(h_scaled, IMG_AREA_H - int(pan_y))
            dx1, dy1 = max(0, int(pan_x)), max(0, int(pan_y))
            dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)

            if sx1 < sx2 and sy1 < sy2:
                img_area[dy1:dy2, dx1:dx2] = img_scaled[sy1:sy2, sx1:sx2]

            def norm_to_area(nx, ny):
                return (int(nx * w_scaled + pan_x), int(ny * h_scaled + pan_y))

            for obj in poligonos_da_imagem:
                c_id = obj["class_id"]
                pts_r = [norm_to_area(nx, ny) for nx, ny in obj["points"]]
                for i in range(len(pts_r)):
                    cv2.line(img_area, pts_r[i], pts_r[(i + 1) % len(pts_r)], CLASSES[c_id]["color"], 2)
                    cv2.circle(img_area, pts_r[i], 3, (0, 255, 255), -1)
                if pts_r:
                    cv2.putText(img_area, CLASSES[c_id]["name"], (pts_r[0][0], pts_r[0][1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, CLASSES[c_id]["color"], 1, cv2.LINE_AA)

            if poligono_atual:
                pts_r = [norm_to_area(nx, ny) for nx, ny in poligono_atual]
                for i in range(len(pts_r) - 1):
                    cv2.line(img_area, pts_r[i], pts_r[i+1], (0, 0, 255), 2)
                for pt in pts_r:
                    cv2.circle(img_area, pt, 4, (0, 0, 255), -1)

            img_render[PANEL_H:CANVAS_H, 0:CANVAS_W] = img_area

            cv2.rectangle(img_render, (0, 0), (CANVAS_W, 65), (30, 30, 30), -1)
            botoes_ui.clear()

            desenhar_botao(img_render, "voltar", 20, 12, 100, 40, (70, 70, 70), "<- Voltar")
            desenhar_botao(img_render, "limpar", 130, 12, 100, 40, (50, 50, 160), "Limpar")

            cx = CANVAS_W // 2
            desenhar_botao(img_render, "zoom_out", cx - 90, 12, 40, 40, (60, 60, 60), "-")
            cv2.rectangle(img_render, (cx - 50, 12), (cx + 50, 52), (20, 20, 20), -1)
            cv2.rectangle(img_render, (cx - 50, 12), (cx + 50, 52), (90, 90, 90), 1)
            t_zoom = f"{int(zoom_mult*100)}%"
            (tw, th), _ = cv2.getTextSize(t_zoom, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(img_render, t_zoom, (cx - tw//2, 12 + (40 + th)//2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
            desenhar_botao(img_render, "zoom_in", cx + 50, 12, 40, 40, (60, 60, 60), "+")

            desenhar_botao(img_render, "ir_para", CANVAS_W - 370, 12, 100, 40, (90, 50, 120), "Ir p/ No")
            desenhar_botao(img_render, "proxima", CANVAS_W - 260, 12, 100, 40, (70, 70, 70), "Pular ->")
            desenhar_botao(img_render, "salvar", CANVAS_W - 150, 12, 130, 40, (40, 140, 40), "SALVAR (OK)", (255,255,255))

            cv2.rectangle(img_render, (0, 65), (CANVAS_W, 100), (18, 18, 18), -1)
            cv2.line(img_render, (0, 65), (CANVAS_W, 65), (50, 50, 50), 1)
            cv2.line(img_render, (0, 100), (CANVAS_W, 100), (50, 50, 50), 1)

            cv2.rectangle(img_render, (20, 75), (35, 90), CLASSES[classe_ativa_id]["color"], -1)
            cv2.rectangle(img_render, (20, 75), (35, 90), (100, 100, 100), 1)
            cv2.putText(img_render, f"CLASSE ATIVA: [{classe_ativa_id}] {CLASSES[classe_ativa_id]['name'].upper()}", (45, 87), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

            txt_status = f"[Scroll] Zoom | [Botao Meio] Arrastar | {idx+1}/{len(imagens)} - {img_name}"
            (sw, sh), _ = cv2.getTextSize(txt_status, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(img_render, txt_status, (CANVAS_W - sw - 20, 87), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow("Bayerl Vision - Labeler Pro", img_render)
            
            k = cv2.waitKey(30) & 0xFF
            if 48 <= k <= 49: classe_ativa_id = k - 48
            if k in [115, 83]: comando_acao = "salvar" 

            if comando_acao == "ir_para":
                n_idx = abrir_modal_input(img_render, len(imagens))
                if n_idx is not None: idx = n_idx
                comando_acao = None
                break
            elif comando_acao == "salvar":
                salvar_labels(label_path)
                idx += 1
                break
            elif comando_acao == "proxima":
                idx += 1
                break
            elif comando_acao == "voltar":
                if idx > 0: idx -= 1
                break
            elif comando_acao == "limpar":
                poligonos_da_imagem, poligono_atual, comando_acao = [], [], None

            if cv2.getWindowProperty("Bayerl Vision - Labeler Pro", cv2.WND_PROP_VISIBLE) < 1: return

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()