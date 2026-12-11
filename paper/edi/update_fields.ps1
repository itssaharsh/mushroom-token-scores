# usage: update_fields.ps1 in.docx out.docx out.pdf   (Word COM: updates TOC, lists of figures/tables and SEQ fields)
param([string]$In, [string]$Out, [string]$Pdf)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
  $d = $w.Documents.Open($In, $false, $false)
  for ($pass = 0; $pass -lt 2; $pass++) {   # second pass: page numbers after the lists themselves took space
    $d.Fields.Update() | Out-Null
    foreach ($t in $d.TablesOfContents) { $t.Update() | Out-Null }
    foreach ($t in $d.TablesOfFigures) { $t.Update() | Out-Null }
  }
  "TOC=$($d.TablesOfContents.Count) TOF=$($d.TablesOfFigures.Count) pages=$($d.ComputeStatistics(2))"
  $d.SaveAs2($Out, 16)
  $d.SaveAs2($Pdf, 17)
  $d.Close($false)
} finally { $w.Quit() }
