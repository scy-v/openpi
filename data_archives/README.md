# PIKA 双腕数据

[GitHub Release 的四个压缩包](https://github.com/scy-v/openpi/releases/tag/pika-data-20261213)分别对应普通版和鱼眼版的原始数据与首帧数据。每份数据包含 53 个 episode、18,131 帧，采样频率为 30 FPS。

| 文件名前缀 | 解压位置 | 格式 |
| --- | --- | --- |
| `raw_data-` | `data/raw_data/` | LeRobot v2.1，原始绝对位姿 |
| `firstframe_data-` | `data/firstframe_data/` | LeRobot v3.0，左右手各自首帧坐标系下的位姿 |

文件名含 `fisheye` 的是鱼眼版。两个版本的图像不同，状态和动作相同。对应的 OpenPI 归一化统计已放在 `assets/pi05_finetune_dual_ur_pika/<repo_id>/norm_stats.json`。

## 在仓库根目录恢复数据

使用已登录的 GitHub CLI，在 `Pika` 分支执行以下命令。解压会保留本地已有文件。若提示同名文件已存在，请先核对本地数据。

```bash
gh release download pika-data-20261213 --repo scy-v/openpi --pattern '*.tar.gz' --dir data_archives --skip-existing
sha256sum -c data_archives/SHA256SUMS && for archive in data_archives/*.tar.gz; do
    tar -xzkf "$archive" || break
done
export HF_LEROBOT_HOME="$PWD/data/firstframe_data"
```

只需训练数据时，可从上面的 Release 页面下载并解压 `firstframe_data-*.tar.gz`。在训练配置或 `--data.repo-id` 中指定以下目录名。

- 普通版 `pika-20261213-195049-first-frame`
- 鱼眼版 `pika-fisheye-20261213-195049-first-frame`

两手各 7 维，依次为 XYZ、RPY（弧度）和夹爪。首帧数据保留下一帧动作目标。训练时由 `TCPEulerRelativeActions` 将未来目标转换到当前 TCP 坐标系，夹爪指令保持不变。
