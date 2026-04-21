# Ultra_gesture（智能手势）

基于 PySide6 + MediaPipe + Ultralytics YOLO 的桌面手势/屏幕识别小工具。

## 环境

- Windows（当前鼠标模拟为 Win32 API）
- Python 3.10+

```bash
pip install -r requirements.txt
```

## 资源与模型

- Qt 资源已编译进 `resources_rc.py`（由 `resources.qrc` 生成）。若你修改了 `resources.qrc` 或 `resources/` 下图片，可执行：

  ```bash
  pyside6-rcc resources.qrc -o resources_rc.py
  ```

- **YOLO 权重**：将 `yolo26s.pt`（或你自选的 `.pt`）放在项目根目录，或在程序内设置里填写路径。参见 `models/README.md`。
- **手势 `.task`**：见 `models/README.md`。

## 运行

```bash
python main.py
```

## 许可证

若对外分发，请自行补充许可证文件。
