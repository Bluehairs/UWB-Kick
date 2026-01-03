import os
import ctypes

TARGET_PATH = r"D:\APP\Library\bin"

def is_path_in_env(path):
    env_path = os.environ.get("PATH", "")
    return any(p.strip().lower() == path.lower() for p in env_path.split(";"))

def main():
    print("🔍 正在检查系统 PATH 中是否包含：", TARGET_PATH)
    if is_path_in_env(TARGET_PATH):
        print("✅ 已存在，无需修改。")
    else:
        print("❌ 未检测到该路径。")
        print("\n👉 请将以下路径手动添加到系统环境变量 PATH 中：")
        print(f"\n    {TARGET_PATH}")
        print("\n⚙️ 方法：控制面板 > 系统 > 高级系统设置 > 环境变量 > Path > 编辑 > 新建")

        # 可选：尝试管理员自动写入（仅提示，不自动执行）
        print("\n🛑 出于安全考虑，此脚本不会自动写入系统 PATH，推荐手动操作。")
        print("如果你希望自动添加，也可以以管理员身份运行以下命令：\n")
        print(f"""setx PATH "%PATH%;{TARGET_PATH}" /M""")
        print("⚠️ 注意：该操作会重写 PATH，谨慎使用！")

if __name__ == "__main__":
    # 检查是否为管理员（防止误操作）
    if not ctypes.windll.shell32.IsUserAnAdmin():
        print("⚠️ 请右键以『管理员身份』运行本脚本以检测完整系统 PATH")
    main()
