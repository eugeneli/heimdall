# winface.ps1 W H : gray8 frames on stdin -> one line per frame "x,y,w,h;..." on stdout (Windows built-in FaceDetector)
param([int]$w,[int]$h)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.FaceAnalysis.FaceDetector,Windows.Media.FaceAnalysis,ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$as=([System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
function Wait-Op($op,$t){$k=$as.MakeGenericMethod($t).Invoke($null,@($op));$k.Wait();$k.Result}
$d=Wait-Op ([Windows.Media.FaceAnalysis.FaceDetector]::CreateAsync()) ([Windows.Media.FaceAnalysis.FaceDetector])
$d.MinDetectableFaceSize=New-Object Windows.Graphics.Imaging.BitmapSize -Property @{Width=24;Height=24}
$lt=[System.Collections.Generic.IList[Windows.Media.FaceAnalysis.DetectedFace]]
$fs=[Console]::OpenStandardInput();$b=New-Object byte[] ($w*$h)
while($true){
 $n=0;while($n -lt $b.Length){$r=$fs.Read($b,$n,$b.Length-$n);if($r -le 0){break};$n+=$r}
 if($n -lt $b.Length){break}
 $buf=[System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions]::AsBuffer($b)
 $bm=[Windows.Graphics.Imaging.SoftwareBitmap]::CreateCopyFromBuffer($buf,[Windows.Graphics.Imaging.BitmapPixelFormat]::Gray8,$w,$h)
 $r=Wait-Op ($d.DetectFacesAsync($bm)) $lt
 [Console]::Out.WriteLine('F'+(($r|%{"$($_.FaceBox.X),$($_.FaceBox.Y),$($_.FaceBox.Width),$($_.FaceBox.Height)"}) -join ';'));$bm.Dispose()}
