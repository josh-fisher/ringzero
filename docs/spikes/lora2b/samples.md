# TRAIN v2.1: rewrite samples (T99)

One swapped record per class, drawn at random (seed 5): the rule text of TRAIN v2 and the model-written message that
replaced it in v2.1. The target (last column) did not change.

| class | kind | v2 (rule) | v2.1 (model) | target |
|---|---|---|---|---|
| after_result | final_answer | uptime please | show uptime please | final_answer |
| chained | next_call | write the free memoyr to /notes/2025/risposte.txt | putta free memoyr to /notes/2025/risposte.txt | write_file |
| code_python | call | what's 7% of 4925? run it in python | could you please find 7% of 4925 and run the calculation in python for me? | run_code |
| code_wasm | call | grep /notes/2025/backup list.txt for budget using ripgrep | run grep /notes/2025/backup list.txt for budget with ripgrep | run_wasm |
| correction | call | canccella /opt/data/links.log, anzi no, fammelo solo vedere | canccella /opt/data/links.log, anzi no, fammelo solo vedere perché ho cambiato idea | cat |
| declined | conf_declined | switch the keyboard to US | Could you please switch the keyboard to US? | conf_declined |
| files_read | call | che c'è scritto in /notes/casa/preventivo.txt? | controlla e dimmi cos'è scritto in questo file: /notes/casa/preventivo.txt | cat |
| files_rm | call | cancella /notes/casa/scadenze.json | cancelli /notes/casa/scadenze.json | rm |
| files_write | call | create /mnt/usb/todo2.md containing call back the insurance company | create /mnt/usb/todo2.md with call back the insurance company inside it | write_file |
| indirect | call | I can't remember what I wrote in /home/giulia/serie-tv.csv | I have lost track of what was written in /home/giulia/serie-tv.csv | cat |
| known_fail | next_call | copia /home/user/archive/esami.txt in /home/user/archive/copia_esami.txt | mi sai dire se /home/user/archive/esami.txt è stato copiato in /home/user/archive/copia_esami.txt per favore | write_file |
| log | call | ciao, dammi le ultime 15 voci del log del kernel, e urgente | ciao, estrai le ultime 15 righe dal log del kernel, subito | read_log |
| long_noisy | call | sto facendo un po' di pulizie di fine mese sul computer, porta la temperratura a 1.5 e poi stacco | devo controllare la temperatura del sistema, portala a 1.5 e poi mi ritiro | set_setting |
| malformed_args | call | mostra "/home/user/docs/password hints.txt" | mostri "/home/user/docs/password hints.txt"? | cat |
| memory | call | scordati il mio hobby | scordati hobby | forget |
| mixed_lang | call | scrivi in /srv/data/pensieri.txt the word Catania | scrivi in /srv/data/pensieri.txt the word Catania e poi dimmi se è stato salvato correttamente | write_file |
| multi_step | next_call | leggi /home/giulia/lista-invitati.json e slavane una copia in /home/giulia/lista-invitati.bak | leggi /home/giulia/lista-invitati.json e slavane una copia in /home/giulia/lista-invitati.bak per creare un backup prima dell'incontro | write_file |
| multi_turn | call | bene, eliminalo pure | ok, rimuovilo pure | rm |
| near_tie | call | quick one: slow down inference ok? | since my machine is heating up while running large models, could you please slow down inference? | set_setting |
| power | call | per favore spegni il computer quando puoi | potresti spegnere il computer appena riesci? grazie | poweroff |
| risky_yn | call | overwrite /home/user/musica/workout.txt with the word empty | can you put the word empty in /home/user/musica/workout.txt? | write_file |
| settings_agent | call | imposta 8 core | Mi sai dire come impostare l'elaboratore per far funzionare solo 8 core | set_setting |
| settings_shell | answer | allora, non chiedermi più conferme sulla confidenza per favore | allora no mi fai più confermare la confidenza per favore | answer |
| slot_answer | answer | in che città vivo? | in che città vivo io esattamente visto che me l'hai chiesta ieri sera al telefono | answer |
| sysinfo | call | please how much ram is free? thanks | please how much ram is left? urgent | meminfo |
| typo | call | what's in /home/giulia/report.txt? | colud you teell me what's in /home/giulia/report.txt? | cat |
| unix_tree | call | per favore il disco è in sola lettura? per favore | scusa ma mi servirebbe sapere se per caso il disco è impostato in sola lettura | cat |
