import os
import sys

def create_shortcuts():
    import win32com.client
    shell = win32com.client.Dispatch("WScript.Shell")
    
    project_dir = r"C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover"
    main_py = os.path.join(project_dir, "src", "main.py")
    pythonw_exe = sys.executable.replace("python.exe", "pythonw.exe")
    python_exe = sys.executable

    # 1. Desktop shortcut (visible, runs pythonw)
    desktop = shell.SpecialFolders("Desktop")
    shortcut_path = os.path.join(desktop, "Silence Remover AI.lnk")
    shortcut = shell.CreateShortCut(shortcut_path)
    shortcut.TargetPath = pythonw_exe
    shortcut.Arguments = f'"{main_py}"'
    shortcut.WorkingDirectory = project_dir
    shortcut.Description = "DaVinci Resolve Silence Remover (AI)"
    shortcut.IconLocation = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe,0"
    shortcut.save()
    print("Created Desktop shortcut:", shortcut_path)

    # 2. Windows Startup folder (auto-starts on PC boot)
    startup = shell.SpecialFolders("Startup")
    startup_path = os.path.join(startup, "SilenceRemover_AutoStart.lnk")
    startup_sc = shell.CreateShortCut(startup_path)
    startup_sc.TargetPath = pythonw_exe
    startup_sc.Arguments = f'"{main_py}"'
    startup_sc.WorkingDirectory = project_dir
    startup_sc.Description = "DaVinci Resolve Silence Remover Background Service"
    startup_sc.save()
    print("Created Windows Startup shortcut:", startup_path)

if __name__ == "__main__":
    create_shortcuts()
