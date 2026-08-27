# volsmoke

3D グリッド上の流体方程式（Navier–Stokes 方程式）を GPU で解き、密度場と温度場をボリュームレイマーチで立体描画する、リアルタイムの煙・炎デモです。

ウィンドウ内のスライダーで炎や煙を調整できます。自作エンジン [MitiruEngine](https://github.com/mogmog-0110/MitiruEngine) の DirectX 12 コンピュート基盤上に実装しています。

![montage](media/montage.gif)
![presets](media/presets.png)

## レンダリングの流れ

128³ グリッドを使用し、1 フレームごとに次の処理を実行します。

注入 → 移流 → 浮力 → 渦 confinement → 圧力射影（Jacobi 法、40 反復）→ ボリュームレイマーチ

炎は温度を黒体放射色へ写像して発光させます。煙には、光源方向への追加のレイマーチによって自己影を付けます。

すべてのフィールドを `RWTexture3D` で読み書きする、全コンピュート実装です。

## ビルド

Windows、Visual Studio 2022、C++20 を使用します。

```bash
cmake -B build -G Ninja -DMITIRU_ROOT=E:/user/MitiruEngine
cmake --build build
```

## 実行

```bash
volsmoke --interactive                            # ウィンドウ内でレイアウト、プリセット、スライダーを調整
volsmoke --interactive --compare fire,blue,smoke # 複数のプリセットを横並びで同時比較
volsmoke --compare fire,blue,smoke --out a.png   # ヘッドレスで画像を 1 枚出力
```

利用できるプリセットは `fire`、`blue`、`torch`、`smoke`、`ink` です。

ウィンドウ内の Layout ボタンで表示を 1〜4 面に変更し、各タイルのプリセットを切り替えられます。

## 参考文献

- Stam, *Stable Fluids* (1999)
- Fedkiw, Stam & Jensen, *Visual Simulation of Smoke* (2001)
- Nguyen, Fedkiw & Jensen, *Animation of Fire* (2002)
- Crane, Llamas & Tariq, *GPU Gems 3* (2007)

---

Copyright (c) 2026 mogmog-0110
