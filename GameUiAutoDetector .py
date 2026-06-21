# TemplateWithROI.pyからテンプレート設定をインポート
from TemplateWithROI import TEMPLATE_CONFIG

import cv2
import os

# キャプチャ設定
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

template_dir = 'template image'

# テンプレート画像を格納する辞書を初期化
templates = {}
# インポートしたTEMPLATE_CONFIGの各要素に対して処理を繰り返す
for fname, x, y, w, h in TEMPLATE_CONFIG:
    # 指定されたファイルパスから画像を読み込む（BGR形式）
    img = cv2.imread(os.path.join(template_dir, fname))
    # 画像が読み込めなかった場合はエラーメッセージを表示して終了
    if img is None:
        print(f"エラー: {fname} が読み込めません。")
        exit()
    # 読み込んだBGR画像をグレースケールに変換
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # ファイル名をキーとして、グレースケール画像とROI座標を辞書に保存
    templates[fname] = {'img': gray_img, 'roi': (x, y, w, h)}

# 以降のコードは変更なし
threshold = 0.9
is_running = True
last_detected = []

# メインループ：ビデオから１フレーム取得できる限り継続
while is_running:
    # キャプチャから次のフレームを読み込む
    ret, frame = cap.read()
    # フレーム読み込みに失敗した場合（終了など）ループを抜ける
    if not ret:
        break

    # 取得したフレームをBGRからグレースケールに変換
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 現フレームで検出された画像名を格納するリストを初期化
    detected_list = []
    
    # 辞書に格納されたテンプレート画像を１つずつ処理
    for name, data in templates.items():
        # 処理対象のテンプレート画像（グレースケール）を取得
        temp = data['img']
        # テンプレートを探索するROI領域の座標と寸法を取得
        x, y, w, h = data['roi']
        
        # 指定されたROI領域をグレースケールフレームから切り出す
        roi_frame = gray_frame[y:y+h, x:x+w]
        
        # 切り出したROIがテンプレートより小さい場合はスキップ
        if roi_frame.shape[0] < temp.shape[0] or roi_frame.shape[1] < temp.shape[1]:
            continue

        # ROI領域内でテンプレートマッチングを実行（正規化相互相関を使用）
        res = cv2.matchTemplate(roi_frame, temp, cv2.TM_CCOEFF_NORMED)
        # マッチング結果から最大値（最もよく一致した度合い）を取得
        _, max_val, _, _ = cv2.minMaxLoc(res)
        
        # マッチング度が閾値以上である場合は検出されたと判定
        if max_val >= threshold:
            # 検出されたテンプレート名をリストに追加
            detected_list.append(name)
            # フレーム上のROI領域を緑色の矩形で描画
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # ROI左上にテンプレート名をテキスト表示
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # "Shine_finish.jpg"が検出された場合は終了条件として扱う
            if name == "Shine_finish.jpg":
                # 終了メッセージをターミナルに出力
                print("finishを検知しました。プログラムを終了します。")
                # ループを終了するフラグをFalseに設定
                is_running = False
                # 内側のループを抜ける
                break

    # ループが続いており、かつ検出内容が前回から変化した場合
    if is_running and detected_list != last_detected:
        # 検出されたテンプレートがある場合
        if detected_list:
            # 検出された画像名一覧をターミナルに出力
            print(f"検知中: {', '.join(detected_list)}")
            # 今回の検出結果を保存して次フレームとの比較に使用
            last_detected = detected_list

    # 現在のフレーム（矩形とテキスト付き）をウィンドウに表示
    cv2.imshow('ROI Template Detection (Grayscale)', frame)
    
    # キーボード入力を待機（1ミリ秒）し、'q'キーが押されたらループを終了
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ビデオキャプチャオブジェクトを終了して資源を解放
cap.release()
# OpenCVで作成されたすべてのウィンドウを閉じる
cv2.destroyAllWindows()