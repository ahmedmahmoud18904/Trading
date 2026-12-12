# ظبط الكمبيوتر عشان رادار البورصة ميفوّتش الساعة 2:00
# شغّله مرة واحدة: كليك يمين على الملف ← Run with PowerShell
# (لو طلب صلاحيات Administrator وافق)

$ErrorActionPreference = "Stop"
$name = "EGX-Radar-Worker"

# 1) المهمة المجدولة: تصحّي الجهاز من النوم + تشتغل على البطارية + لو فاتها ميعاد تشتغل أول ما الجهاز يصحى
$t = Get-ScheduledTask -TaskName $name
$t.Settings.WakeToRun = $true
$t.Settings.DisallowStartIfOnBatteries = $false
$t.Settings.StopIfGoingOnBatteries = $false
$t.Settings.StartWhenAvailable = $true
Set-ScheduledTask -InputObject $t | Out-Null
Write-Host "OK  المهمة المجدولة: بتصحّي الجهاز وبتشتغل على البطارية"

# 2) السماح لمؤقتات الصحيان وهو على الشاحن بس (على البطارية لأ — عشان ميصحاش في الشنطة)
powercfg /setacvalueindex SCHEME_CURRENT SUB_SLEEP RTCWAKE 1
powercfg /setactive SCHEME_CURRENT
Write-Host "OK  الصحيان التلقائي مسموح وهو على الشاحن"

# 3) اختياري: لو بتقفل غطا اللابتوب وهو على الشاحن، يفضل شغال بدل ما ينام
#    شيل علامة # من السطرين اللي جايين لو عايز ده
# powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
# powercfg /setactive SCHEME_CURRENT

$s = (Get-ScheduledTask -TaskName $name).Settings
Write-Host ""
Write-Host "WakeToRun=$($s.WakeToRun)  OnBattery=$(-not $s.DisallowStartIfOnBatteries)  StartWhenAvailable=$($s.StartWhenAvailable)"
Write-Host "خلاص. أيام التداول: سيب اللابتوب على الشاحن — البوت بيمنعه ينام من 9:15 لـ 3:30 بس."
Read-Host "اضغط Enter للخروج"
