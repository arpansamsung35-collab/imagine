using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Imagine Setup")]
[assembly: AssemblyDescription("Installer for Imagine AI Video Auto-Editor")]
[assembly: AssemblyCompany("Imagine Studio")]
[assembly: AssemblyProduct("Imagine AI Video Auto-Editor")]
[assembly: AssemblyCopyright("Copyright (c) 2026 Imagine Studio")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace ImagineSetup
{
    [ComImport]
    [Guid("00021401-0000-0000-C000-000000000046")]
    internal class ShellLink { }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("000214F9-0000-0000-C000-000000000046")]
    internal interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszFile, int cchMaxPath, IntPtr pfd, int fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszName, int cchMaxName);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszDir, int cchMaxPath);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszArgs, int cchMaxPath);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszIconPath, int cchIconPath, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, int dwReserved);
        void Resolve(IntPtr hwnd, int fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            string targetDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Programs",
                "Imagine"
            );
            bool quiet = false;
            bool launchAfter = true;

            foreach (string raw in args)
            {
                if (raw.StartsWith("--dir=", StringComparison.OrdinalIgnoreCase))
                    targetDir = raw.Substring(6).Trim('"');
                else if (string.Equals(raw, "--quiet", StringComparison.OrdinalIgnoreCase))
                    quiet = true;
                else if (string.Equals(raw, "--no-launch", StringComparison.OrdinalIgnoreCase))
                    launchAfter = false;
            }

            if (quiet)
            {
                try
                {
                    InstallPayload(targetDir, null);
                    if (launchAfter)
                        LaunchExe(Path.Combine(targetDir, "Imagine.exe"));
                    return 0;
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine(ex.ToString());
                    return 1;
                }
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            using (var form = new SetupForm(targetDir, launchAfter))
            {
                Application.Run(form);
                return form.InstallSucceeded ? 0 : 1;
            }
        }

        internal static void InstallPayload(string targetDir, Action<int, string> onProgress)
        {
            Assembly asm = Assembly.GetExecutingAssembly();
            using (Stream payloadStream = asm.GetManifestResourceStream("ImaginePayload.zip"))
            {
                if (payloadStream == null)
                    throw new InvalidDataException("Embedded ImaginePayload.zip resource was not found.");

                if (onProgress != null) onProgress(2, "Preparing install directory...");
                Directory.CreateDirectory(targetDir);
                string internalDir = Path.Combine(targetDir, "_internal");
                if (Directory.Exists(internalDir))
                {
                    try { Directory.Delete(internalDir, true); } catch { }
                }

                string fullTarget = Path.GetFullPath(targetDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
                using (var archive = new ZipArchive(payloadStream, ZipArchiveMode.Read, false))
                {
                    int total = Math.Max(1, archive.Entries.Count);
                    int done = 0;
                    int lastPct = -1;

                    foreach (ZipArchiveEntry entry in archive.Entries)
                    {
                        done++;
                        string rel = entry.FullName.Replace('/', Path.DirectorySeparatorChar);
                        if (rel.StartsWith("Imagine" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                            rel = rel.Substring("Imagine".Length + 1);
                        else if (string.Equals(rel.TrimEnd(Path.DirectorySeparatorChar), "Imagine", StringComparison.OrdinalIgnoreCase))
                            rel = "";

                        if (string.IsNullOrEmpty(rel))
                            continue;

                        string destPath = Path.GetFullPath(Path.Combine(targetDir, rel));
                        if (!destPath.StartsWith(fullTarget, StringComparison.OrdinalIgnoreCase))
                            continue;

                        if (string.IsNullOrEmpty(entry.Name))
                        {
                            Directory.CreateDirectory(destPath);
                            continue;
                        }

                        string parent = Path.GetDirectoryName(destPath);
                        if (!string.IsNullOrEmpty(parent))
                            Directory.CreateDirectory(parent);

                        using (Stream src = entry.Open())
                        using (var outFs = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None))
                        {
                            src.CopyTo(outFs, 131072);
                        }

                        int pct = Math.Min(98, Math.Max(3, (int)((done * 95L) / total) + 3));
                        if (pct != lastPct && onProgress != null)
                        {
                            lastPct = pct;
                            onProgress(pct, string.Format("Installing Imagine... {0}% ({1}/{2})", pct, done, total));
                        }
                    }
                }
            }

            string exePath = Path.Combine(targetDir, "Imagine.exe");
            if (!File.Exists(exePath))
                throw new FileNotFoundException("Imagine.exe was not extracted properly.", exePath);

            EnsureWebView2Runtime(onProgress);

            if (onProgress != null) onProgress(99, "Creating Desktop & Start Menu shortcuts...");
            CreateShortcut(
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "Imagine.lnk"),
                exePath,
                targetDir,
                "Imagine AI Video Auto-Editor"
            );
            string startPrograms = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.StartMenu),
                "Programs",
                "Imagine.lnk"
            );
            CreateShortcut(startPrograms, exePath, targetDir, "Imagine AI Video Auto-Editor");

            if (onProgress != null) onProgress(100, "Ready! Launching Imagine...");
        }

        private static bool HasWebView2Runtime()
        {
            const string clientGuid = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
            try
            {
                string[] regRoots =
                {
                    @"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\" + clientGuid,
                    @"SOFTWARE\Microsoft\EdgeUpdate\Clients\" + clientGuid,
                };
                foreach (string sub in regRoots)
                {
                    using (RegistryKey k = Registry.LocalMachine.OpenSubKey(sub))
                    {
                        if (k != null)
                        {
                            string pv = Convert.ToString(k.GetValue("pv") ?? "").Trim();
                            if (!string.IsNullOrEmpty(pv) && pv != "0.0.0.0") return true;
                        }
                    }
                    using (RegistryKey k = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\EdgeUpdate\Clients\" + clientGuid))
                    {
                        if (k != null)
                        {
                            string pv = Convert.ToString(k.GetValue("pv") ?? "").Trim();
                            if (!string.IsNullOrEmpty(pv) && pv != "0.0.0.0") return true;
                        }
                    }
                }
            }
            catch { }

            string[] baseDirs =
            {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), "Microsoft", "EdgeWebView", "Application"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Microsoft", "EdgeWebView", "Application"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Microsoft", "EdgeWebView", "Application"),
            };
            foreach (string bd in baseDirs)
            {
                try
                {
                    if (!Directory.Exists(bd)) continue;
                    foreach (string verDir in Directory.GetDirectories(bd))
                    {
                        if (File.Exists(Path.Combine(verDir, "msedgewebview2.exe")))
                            return true;
                    }
                }
                catch { }
            }
            return false;
        }

        private static void EnsureWebView2Runtime(Action<int, string> onProgress)
        {
            if (HasWebView2Runtime()) return;
            try
            {
                Assembly asm = Assembly.GetExecutingAssembly();
                using (Stream wvStream = asm.GetManifestResourceStream("MicrosoftEdgeWebview2Setup.exe"))
                {
                    if (wvStream == null) return;
                    if (onProgress != null) onProgress(98, "Installing Microsoft Edge WebView2 Runtime...");
                    string tmpSetup = Path.Combine(Path.GetTempPath(), "Imagine_MicrosoftEdgeWebview2Setup.exe");
                    using (var fs = new FileStream(tmpSetup, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        wvStream.CopyTo(fs, 131072);
                    }
                    var psi = new ProcessStartInfo
                    {
                        FileName = tmpSetup,
                        Arguments = "/silent /install",
                        UseShellExecute = false,
                        CreateNoWindow = true,
                    };
                    using (Process proc = Process.Start(psi))
                    {
                        if (proc != null)
                            proc.WaitForExit(90000);
                    }
                    try { File.Delete(tmpSetup); } catch { }
                }
            }
            catch { }
        }

        private static void CreateShortcut(string lnkPath, string targetExe, string workDir, string desc)
        {
            try
            {
                string parent = Path.GetDirectoryName(lnkPath);
                if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);
                IShellLinkW link = (IShellLinkW)new ShellLink();
                link.SetPath(targetExe);
                link.SetWorkingDirectory(workDir);
                link.SetDescription(desc);
                link.SetIconLocation(targetExe, 0);
                IPersistFile file = (IPersistFile)link;
                file.Save(lnkPath, false);
            }
            catch { }
        }

        internal static void LaunchExe(string exePath)
        {
            var psi = new System.Diagnostics.ProcessStartInfo
            {
                FileName = exePath,
                WorkingDirectory = Path.GetDirectoryName(exePath) ?? "",
                UseShellExecute = true,
            };
            System.Diagnostics.Process.Start(psi);
        }
    }

    internal sealed class SetupForm : Form
    {
        private readonly string _targetDir;
        private readonly bool _launchAfter;
        private readonly Label _titleLbl;
        private readonly Label _statusLbl;
        private readonly ProgressBar _bar;
        private readonly Label _pathLbl;

        public bool InstallSucceeded { get; private set; }

        public SetupForm(string targetDir, bool launchAfter)
        {
            _targetDir = targetDir;
            _launchAfter = launchAfter;

            Text = "Imagine Setup";
            Width = 480;
            Height = 205;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(9, 9, 11);
            ForeColor = Color.FromArgb(244, 244, 245);
            try { Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location); } catch { }

            _titleLbl = new Label
            {
                Text = "Imagine — AI Video Auto-Editor",
                Font = new Font("Segoe UI", 12.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(244, 244, 245),
                Left = 24,
                Top = 22,
                Width = 420,
                Height = 28,
            };
            _statusLbl = new Label
            {
                Text = "Unpacking runtime, FFmpeg & AI tools...",
                Font = new Font("Segoe UI", 9.5f),
                ForeColor = Color.FromArgb(226, 232, 240),
                Left = 24,
                Top = 58,
                Width = 420,
                Height = 22,
            };
            _bar = new ProgressBar
            {
                Left = 24,
                Top = 90,
                Width = 416,
                Height = 22,
                Minimum = 0,
                Maximum = 100,
                Value = 1,
                Style = ProgressBarStyle.Continuous,
            };
            _pathLbl = new Label
            {
                Text = "Install folder: " + _targetDir,
                Font = new Font("Segoe UI", 8.25f),
                ForeColor = Color.FromArgb(148, 163, 184),
                Left = 24,
                Top = 124,
                Width = 420,
                Height = 24,
            };

            Controls.Add(_titleLbl);
            Controls.Add(_statusLbl);
            Controls.Add(_bar);
            Controls.Add(_pathLbl);

            Shown += (s, e) => BeginInstall();
        }

        private void BeginInstall()
        {
            Task.Run(() =>
            {
                try
                {
                    Program.InstallPayload(_targetDir, (pct, msg) =>
                    {
                        if (IsDisposed) return;
                        BeginInvoke((Action)(() =>
                        {
                            _bar.Value = Math.Min(100, Math.Max(0, pct));
                            _statusLbl.Text = msg;
                        }));
                    });
                    InstallSucceeded = true;
                    BeginInvoke((Action)(() =>
                    {
                        if (_launchAfter)
                            Program.LaunchExe(Path.Combine(_targetDir, "Imagine.exe"));
                        Close();
                    }));
                }
                catch (Exception ex)
                {
                    InstallSucceeded = false;
                    BeginInvoke((Action)(() =>
                    {
                        MessageBox.Show(
                            this,
                            "Imagine installation failed:\n\n" + ex.Message +
                            "\n\nTip: Make sure any open Imagine window is closed and try again.",
                            "Imagine Setup Error",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error
                        );
                        Close();
                    }));
                }
            });
        }
    }
}
