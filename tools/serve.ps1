param([string]$Root = (Join-Path $PSScriptRoot ".."), [int]$Port = 5180)
# 本機預覽用的小型靜態伺服器(只聽 localhost)
$types = @{ ".html"="text/html; charset=utf-8"; ".css"="text/css; charset=utf-8"; ".js"="text/javascript; charset=utf-8"; ".json"="application/json"; ".jpg"="image/jpeg"; ".png"="image/png"; ".svg"="image/svg+xml"; ".md"="text/plain; charset=utf-8"; ".py"="text/plain; charset=utf-8" }
$l = [System.Net.HttpListener]::new(); $l.Prefixes.Add("http://localhost:$Port/"); $l.Start()
$rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\') + '\'
Write-Host "Serving $rootFull on http://localhost:$Port/"
while ($l.IsListening) {
  $c = $l.GetContext(); $p = [Uri]::UnescapeDataString($c.Request.Url.AbsolutePath).TrimStart('/')
  # 開發用:允許把範例訓練紀錄寫進 examples/、把 LLM Wiki 審稿結果寫進 wiki/(只限這兩個資料夾的 .json)
  if ($c.Request.HttpMethod -eq 'PUT') {
    if ($p -match '^(examples|wiki)/[a-z0-9_-]+\.json$') {
      $f = Join-Path $rootFull $p; New-Item -ItemType Directory -Force (Split-Path $f) | Out-Null
      $fs = [IO.File]::Create($f); $c.Request.InputStream.CopyTo($fs); $fs.Close(); $c.Response.StatusCode = 204
    } else { $c.Response.StatusCode = 403 }
    $c.Response.Close(); continue
  }
  if ($p -eq "" -or $p.EndsWith("/")) { $p += "index.html" }
  $f = [IO.Path]::GetFullPath((Join-Path $rootFull $p))
  if ($f.StartsWith($rootFull) -and (Test-Path $f -PathType Leaf)) {
    $b = [IO.File]::ReadAllBytes($f); $t = $types[[IO.Path]::GetExtension($f).ToLower()]; if (-not $t) { $t = "application/octet-stream" }
    $c.Response.ContentType = $t; $c.Response.Headers.Add("Cache-Control", "no-store"); $c.Response.OutputStream.Write($b, 0, $b.Length)
  } else { $c.Response.StatusCode = 404 }
  $c.Response.Close()
}
