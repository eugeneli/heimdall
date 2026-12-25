// Heimdall.exe: starts the app from the release folder; on the first start (or when something is missing) it shows the setup
// that first_run.py does. Built by tools/build_release.py with the C# compiler that comes with Windows (C# 5, .NET Framework 4).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

static class Program {
    public static string Root = Usable(AppDomain.CurrentDomain.BaseDirectory);

    // Triton's bundled compiler can't open paths with characters outside Windows' code page: use the folder's short 8.3 name then
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern int GetShortPathName(string path, StringBuilder buf, int n);
    static string Usable(string dir) {
        var ansi = Encoding.Default; if (ansi.GetString(ansi.GetBytes(dir)) == dir) return dir;
        var b = new StringBuilder(1024); return GetShortPathName(dir, b, b.Capacity) > 0 ? b.ToString() : dir;   // (first_run.py says if it's still unusable)
    }
    public static string Py(string exe) { return Path.Combine(Root, "python", exe); }
    public static string Setup = Path.Combine(Root, "app", "first_run.py");

    public static string Quote(string a) {                     // Windows' rules: backslashes count only before a quote
        var o = new StringBuilder("\""); int bs = 0;
        foreach (var c in a) {
            if (c == '\\') { bs++; continue; }
            if (c == '"') { o.Append('\\', bs * 2 + 1); o.Append('"'); } else { o.Append('\\', bs); o.Append(c); }
            bs = 0;
        }
        return o.Append('\\', bs * 2).Append('"').ToString();
    }

    // runs first_run.py and hands each JSON line to the callback (on a worker thread)
    public static Process Run(string mode, Action<Dictionary<string, object>> line, Action exited) {
        var p = new Process();
        p.StartInfo = new ProcessStartInfo(Py("python.exe"), "-I -X utf8 " + Quote(Setup) + " " + mode);
        p.StartInfo.UseShellExecute = false; p.StartInfo.CreateNoWindow = true; p.StartInfo.RedirectStandardOutput = true;
        p.StartInfo.StandardOutputEncoding = Encoding.UTF8; p.StartInfo.WorkingDirectory = Root; p.EnableRaisingEvents = true;
        var js = new JavaScriptSerializer();
        p.OutputDataReceived += (s, e) => {
            if (string.IsNullOrEmpty(e.Data)) return;
            try { line(js.Deserialize<Dictionary<string, object>>(e.Data)); } catch (ArgumentException) { }
        };
        p.Exited += (s, e) => { p.WaitForExit(); exited(); };
        p.Start(); p.BeginOutputReadLine(); return p;
    }

    public static void StartApp(string[] args) {
        var a = new StringBuilder("-I -X utf8 " + Quote(Path.Combine(Root, "app", "upscaler_gui.py")));
        foreach (var x in args) a.Append(" ").Append(Quote(File.Exists(x) ? Path.GetFullPath(x) : x));     // (the app starts in another folder)
        var i = new ProcessStartInfo(Py("pythonw.exe"), a.ToString()); i.UseShellExecute = false; i.WorkingDirectory = Root;
        Process.Start(i);
    }

    [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
    [STAThread]
    static int Main(string[] args) {
        try { SetProcessDPIAware(); } catch (Exception) { }
        Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false);
        if (!File.Exists(Py("python.exe")) || !File.Exists(Setup)) {
            MessageBox.Show("Some of Heimdall's files are missing. Unzip the whole folder again, then start Heimdall.exe from it.", "Heimdall",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        Application.Run(new SetupForm(args)); return 0;
    }
}

class Bar : Control {                                        // a thin gold bar; Busy: a moving stripe
    public double Value; public bool Busy; double t; Timer tick = new Timer();
    public Bar() { DoubleBuffered = true; Height = 6; tick.Interval = 30; tick.Tick += (s, e) => { t += .015; if (Busy) Invalidate(); }; tick.Start(); }
    protected override void OnPaint(PaintEventArgs e) {
        var g = e.Graphics; g.SmoothingMode = SmoothingMode.AntiAlias; g.Clear(BackColor);
        using (var b = new SolidBrush(Color.FromArgb(46, 46, 54))) g.FillRectangle(b, 0, 0, Width, Height);
        using (var b = new SolidBrush(SetupForm.Gold)) {
            if (Busy) { int w = Width / 4; int x = (int)((t % 1.25) * Width) - w; g.FillRectangle(b, x, 0, w, Height); }
            else g.FillRectangle(b, 0, 0, (int)(Width * Math.Max(0, Math.Min(1, Value))), Height);
        }
    }
}

class SetupForm : Form {
    public static Color Gold = Color.FromArgb(226, 176, 74), Ink = Color.FromArgb(36, 26, 8), Back = Color.FromArgb(22, 22, 26),
                        Text1 = Color.FromArgb(236, 236, 240), Text2 = Color.FromArgb(150, 150, 160);
    string[] args; Process job; bool done, closing; float k = 1;
    int P(int v) { return (int)Math.Round(v * k); }
    Label title = new Label(), step = new Label(), detail = new Label(); Bar bar = new Bar();
    Button go = new Button(), stop = new Button(); PictureBox logo = new PictureBox();

    public SetupForm(string[] a) {
        args = a; Text = "Heimdall"; BackColor = Back; ForeColor = Text1; FormBorderStyle = FormBorderStyle.FixedSingle; MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen; AutoScaleMode = AutoScaleMode.None;      // laid out by hand at this screen's scale (k)
        using (var g = CreateGraphics()) k = g.DpiX / 96f;
        ClientSize = new Size(P(520), P(272)); Font = new Font("Segoe UI", 10f);
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch (ArgumentException) { }
        var png = Path.Combine(Program.Root, "app", "gui", "icons", "heimdall.png");
        if (File.Exists(png)) { logo.Image = Image.FromFile(png); logo.SizeMode = PictureBoxSizeMode.Zoom; }
        logo.SetBounds(P(28), P(28), P(48), P(48));
        title.Font = new Font("Segoe UI Semibold", 15f); title.SetBounds(P(90), P(34), P(400), P(34)); title.Text = "Heimdall";
        step.SetBounds(P(28), P(100), P(464), P(24)); detail.SetBounds(P(28), P(152), P(464), P(66)); detail.ForeColor = Text2; detail.Font = new Font("Segoe UI", 9f);
        bar.SetBounds(P(28), P(134), P(464), P(6)); bar.BackColor = Back; bar.Visible = false;
        Style(go, true); go.SetBounds(P(392), P(222), P(100), P(34)); Style(stop, false); stop.SetBounds(P(284), P(222), P(100), P(34)); stop.Text = "Close";
        go.VisibleChanged += (s, e) => stop.Left = P(go.Visible ? 284 : 392);     // alone, it takes the right-hand place
        go.Click += (s, e) => { detail.ForeColor = Text2; Begin(); }; stop.Click += (s, e) => Close();
        Controls.AddRange(new Control[] { logo, title, step, bar, detail, go, stop });
        go.Visible = false; step.Text = "Starting…"; AcceptButton = go;
        Shown += (s, e) => Plan();
    }

    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr h, int a, ref int v, int n);
    protected override void OnHandleCreated(EventArgs e) {              // a dark title bar, like the app's own
        base.OnHandleCreated(e); int on = 1; try { DwmSetWindowAttribute(Handle, 20, ref on, 4); } catch (Exception) { }
    }

    void Style(Button b, bool main) {
        b.FlatStyle = FlatStyle.Flat; b.FlatAppearance.BorderSize = main ? 0 : 1; b.FlatAppearance.BorderColor = Color.FromArgb(70, 70, 80);
        b.BackColor = main ? Gold : Back; b.ForeColor = main ? Ink : Text1; b.Cursor = Cursors.Hand;
        if (main) b.Font = new Font("Segoe UI Semibold", 10f);
    }

    void UI(Action a) {                                        // (the window may close while a worker thread reports)
        try { if (!IsDisposed && IsHandleCreated) BeginInvoke(a); } catch (InvalidOperationException) { }      // (ObjectDisposedException too)
    }

    void Plan() {                                             // nothing missing: straight to the app, the window never shows long
        Dictionary<string, object> need = null; string err = null; bool ready = false;
        job = Program.Run("plan", m => {
            var ev = (string)m["ev"];
            if (ev == "ready") ready = true; else if (ev == "need") need = m; else if (ev == "error") err = (string)m["text"];
        }, () => UI(() => {
            if (ready) { Launch(); return; }
            object check; if (need != null && need.TryGetValue("check", out check) && (bool)check) { Begin(); return; }      // nothing to download
            if (need != null) {
                var gb = Convert.ToDouble(need["gb"]); bool pk = Convert.ToInt32(need["packages"]) > 0, fs = ((System.Collections.ICollection)need["files"]).Count > 0;
                step.Text = string.Format("Heimdall needs to download its {0} ({1:0.#} GB) before it can start.",
                                          pk && fs ? "models and components" : pk ? "components" : "models", gb);
                step.Height = P(44); detail.Text = "";
                go.Text = "Download"; go.Visible = true; return;
            }
            Fail(err ?? "Heimdall's setup couldn't start. Unzip the whole folder again.");
        }));
    }

    // download speed over the last 8 s, and the time left for everything still to come
    System.Collections.Generic.Queue<double[]> seen = new System.Collections.Generic.Queue<double[]>();
    System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew(); double got, lastD, lastT;
    string Speed(double d, double t, double after) {
        if (t != lastT || d < lastD) { lastT = t; lastD = d; } else { got += d - lastD; lastD = d; }    // a new file: start counting from here
        double now = clock.Elapsed.TotalSeconds; seen.Enqueue(new[] { now, got });
        while (seen.Count > 1 && now - seen.Peek()[0] > 8) seen.Dequeue();
        var first = seen.Peek(); double span = now - first[0];
        if (span < 2) return "";
        double rate = (got - first[1]) / span; if (rate <= 0) return "";
        double left = (t - d + after) / rate;
        int min = (int)Math.Ceiling(left / 60);
        string when = left < 60 ? "under a minute left" : min < 60 ? min + " min left" : string.Format("{0} h {1} min left", min / 60, min % 60);
        return string.Format("  ·  {0:0.0} MB/s  ·  {1}", rate / 1e6, when);
    }

    void Begin() {
        seen.Clear(); got = lastD = lastT = 0;
        // step back to one line: the first screen's two-line heading would cover the bar
        go.Visible = false; stop.Text = "Cancel"; step.Height = P(24); bar.Visible = true; bar.Busy = true; detail.Text = ""; string err = null; bool ready = false;
        job = Program.Run("run", m => UI(() => {
            var ev = (string)m["ev"];
            if (ev == "step") { step.Text = (string)m["text"]; detail.Text = ""; bar.Busy = true; }
            else if (ev == "text") { detail.Text = (string)m["text"]; bar.Busy = m.ContainsKey("busy"); }
            else if (ev == "bytes") {
                double d = Convert.ToDouble(m["done"]), t = Convert.ToDouble(m["total"]); bar.Busy = false; bar.Value = t > 0 ? d / t : 0; bar.Invalidate();
                var line = detail.Text; int i = line.IndexOf("  ·  "); if (i >= 0) line = line.Substring(0, i);
                var size = t > 2e8 ? string.Format("{0:0.0} of {1:0.0} GB", d / 1e9, t / 1e9) : string.Format("{0:0} of {1:0} MB", d / 1e6, t / 1e6);
                if (m.ContainsKey("after")) size += Speed(d, t, Convert.ToDouble(m["after"]));
                detail.Text = line + "  ·  " + size;
            }
            else if (ev == "ready") ready = true;
            else if (ev == "error") err = (string)m["text"];
        }), () => UI(() => {
            if (closing) { Close(); return; }
            if (ready) { Launch(); return; }
            Fail(err ?? "Setup stopped unexpectedly. Details are in data\\setup.log.");
        }));
    }

    void Fail(string text) {
        bar.Visible = false; step.Text = "Setup stopped"; detail.ForeColor = Color.FromArgb(240, 140, 120); detail.Text = text;
        go.Text = "Try again"; go.Visible = true; stop.Text = "Close";
    }

    void Launch() { done = true; Program.StartApp(args); Close(); }

    protected override void OnFormClosing(FormClosingEventArgs e) {
        if (!done && job != null && !job.HasExited) {                         // stop pip and the downloads; parts resume next time
            closing = true;
            try { var k = Process.Start(new ProcessStartInfo("taskkill", "/T /F /PID " + job.Id) { CreateNoWindow = true, UseShellExecute = false }); k.WaitForExit(5000); }
            catch (Exception) { }
        }
        base.OnFormClosing(e);
    }
}
