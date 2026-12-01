' aTrust VPN keepalive: persistent Windows OpenSSH "ssh -N" session.
' ServerAliveInterval=20 sends a keepalive every 20s, which keeps traffic
' flowing through the aTrust tunnel so the server-side idle timer never fires.
' If SSH exits (VPN drop, node reboot), restart it every 30 seconds.
Option Explicit

Dim sh, sshCmd
Set sh = CreateObject("WScript.Shell")

sshCmd = "C:\Windows\System32\OpenSSH\ssh.exe -N" & _
         " -o BatchMode=yes" & _
         " -o ServerAliveInterval=20" & _
         " -o ServerAliveCountMax=3" & _
         " -o TCPKeepAlive=yes" & _
         " -o ConnectTimeout=10" & _
         " -o StrictHostKeyChecking=accept-new" & _
         " -o IdentitiesOnly=yes" & _
         " -i C:\Users\zmh\.ssh\id_ed25519_bupt_gpu" & _
         " ciyw@192.168.20.8"

Do
    sh.Run sshCmd, 0, True
    WScript.Sleep 30000
Loop
