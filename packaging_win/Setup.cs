using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

class Setup {
    static void Extract(string name, string dest) {
        using (var s = Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
        using (var zip = new ZipArchive(s, ZipArchiveMode.Read)) {
            zip.ExtractToDirectory(dest);
        }
    }
    [STAThread]
    static int Main(string[] args) {
        bool check = args.Length == 2 && args[0] == "--test-extract";
        try {
            var dir = check ? Path.GetFullPath(args[1]) :
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Think");
            if (!check && MessageBox.Show("Install Think and its Python runtime in " + dir +
                " and create a desktop shortcut?", "Think setup", MessageBoxButtons.OKCancel) != DialogResult.OK) return 0;
            if (Directory.Exists(dir)) throw new IOException("Folder exists. Choose a clean installation by moving the old folder first.");
            var runtime = Path.Combine(dir, "runtime");
            Directory.CreateDirectory(dir);
            Extract("runtime", runtime);
            Extract("app", dir);
            if (check) return 0;
            var shortcut = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "Think.lnk");
            if (!File.Exists(shortcut)) {
                dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
                dynamic link = shell.CreateShortcut(shortcut);
                link.TargetPath = Path.Combine(runtime, "pythonw.exe");
                link.Arguments = "-E -s main.py";
                link.WorkingDirectory = dir;
                link.Save();
            }
            MessageBox.Show("Installed in " + dir + ". Configure .env from .env.example before using cloud features.", "Think");
            return 0;
        } catch (Exception e) {
            if (!check) MessageBox.Show(e.Message, "Setup failed");
            return 1;
        }
    }
}
