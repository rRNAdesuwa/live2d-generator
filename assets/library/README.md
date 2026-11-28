# 项目配套素材

将 `*-project-assets.zip` 和同版本的 `*-windows-x64.zip` 解压到同一父目录。程序通过同目录的 `INDEX.json` 查找素材。来源、用途和已记录的授权随各素材的清单保留。[素材索引](INDEX.json)

包内有四种嘴型的分件、PSD、可编辑嘴型工程和运行模型，以及脸部阴影、腮红和圈圈眼。角色 03 的骨架模板限定用于原角色。嘴型和部分表情目前只记录了项目内使用授权，需要公开分发时应另行确认。

在项目根目录执行 `py -3.12 -B tools/library_assets.py mouth --kind normal --state wide` 可以验证嘴型路径及 PNG 哈希。`SHA256SUMS-assets.txt` 位于解压后的项目根目录。
