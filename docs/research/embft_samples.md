# Embedder fine-tune data: 50 samples for review (T75)

Drawn at random from `docs/spikes/embft/v2` (seed 11), round-robin over the classes. q is the user message, pos the entry
that must rank first, neg the hard negatives. src: llm (the local model's message), rule (a seed or rule noise).

## 1. contradiction (en, a direct command (tell me, show me, look up, find, check), llm)

- q: `find out when i am having dinner with my in-law again`
- pos: [said] correzione: la cena da mio suocero e' venerdi', non mercoledi'
- neg: [said] la cena da mio suocero e' mercoledi'
- neg: [episode 74] The user asked what time it was and the agent read the clock.
- neg: [fact] city: vivo a Porto

## 2. exact (en, long: one sentence that also says why the user is asking, llm)

- q: `Could you tell me anything about the XR-987X model because I need to know its specifications for my next trip.`
- pos: [said] the oven is a XR-987X, the manual is in the kitchen drawer
- neg: [episode 57] The agent pinged nas-81 at 10.241.136.157; it hosts the backups.
- neg: [said] srv-77 è il pc per la VPN, IP 10.38.208.141
- neg: [fact] host_box_37: la box-37 con indirizzo IP 10.163.81.121 gestisce la rete VPN.

## 3. hub (en, very short: 1 to 3 words, llm)

- q: `Which app?`
- pos: [fact] streaming: ho sottoscritto l'abbonamento a Spotify
- neg: [episode 64] The user asked a question and the agent answered it.
- neg: [episode 63] The user said hi and the agent greeted them back.
- neg: [episode 67] The user asked the agent to repeat the last answer.

## 4. multihop (it, brevissimo: 2-5 parole, llm)

- q: `Che lavoro fa il papà? Daniel`
- pos: [said] Daniel is employed as an electrician
- neg: [said] my father is called Daniel
- neg: [said] Daniel si e' trasferito a Dublino
- neg: [fact] sister: mia sorella si chiama Viola

## 5. owner (en, very short: a fragment of 2 to 5 words, llm)

- q: `look up my neighbor's birthday`
- pos: [said] my neighbour's birthday is on June 10
- neg: [said] il mio compleanno e' il 8 novembre
- neg: [fact] father_in_law_birthday: my father-in-law's birthday is on August 24
- neg: [fact] neighbour_job: my neighbor has a job at a library

## 6. para (en, in a hurry, slightly stressed, llm)

- q: `I need to know right now what songs I put on while working.`
- pos: [said] lavoro ascoltando musica elettronica, una scelta mia per concentrarmi meglio.
- neg: [said] I go to bed around 0:00
- neg: [fact] home_city: I live in Lione
- neg: [fact] streaming: subscribed to Spotify

## 7. pointer (en, in a hurry, slightly stressed, llm)

- q: `do you have the info about how many days my lease needs notice to end`
- pos: [/opt/lavoro/contratto_affitto.txt] Contratto di locazione: canone 620 euro al mese, deposito di tre mensilita', disdetta con sei mesi di preavviso.
- neg: [episode 42] The agent read /opt/lavoro/contratto_affitto.txt aloud for the user.
- neg: [fact] files: the notes are in /opt/lavoro/contratto_affitto.txt
- neg: [/opt/lavoro/garanzia_lavatrice.txt] Lavatrice acquistata il 27 dicembre, garanzia di 3 anni, assistenza al numero 800 96 948.

## 8. raw (en, polite and formal, llm)

- q: `Who is the person you regularly take to the swimming pool and at what time do you go together?`
- pos: [said] il martedi' porto mia figlia a nuoto
- neg: [fact] gym: la palestra chiude alle 22
- neg: [said] I actually read a book for an hour every single evening before I go to bed.
- neg: [said] in vacanza preferisco la montagna al mare

## 9. sibling (en, in a hurry, slightly stressed, llm)

- q: `urgent my printer queue is stuck how do i cancel it?`
- pos: [manual: Cancel a print job] Asked as: how do I stop printing, come annullo una stampa, cancel the print / `cancel ID` removes a job from the queue; `lpstat -o` lists the queued jobs and their ids.
- neg: [manual: Print a file] Asked as: how do I print a document, come stampo un file, print this / `lp FILE` sends a file to the default printer; `lp -n 2 FILE` prints two copies.
- neg: [manual: Choose the default printer] Asked as: which printer is used, come cambio stampante predefinita, set default printer / `lpoptions -d NAME` makes NAME the default printer for every later job.
- neg: [manual: Test a connection] Asked as: is the internet working, la rete funziona, check connectivity / `ping -c 3 HOST` sends three packets and prints the round-trip times and the loss.

## 10. table (en, in a hurry, slightly stressed, llm)

- q: `Can you look up which plan Henry has in the customers table?`
- pos: [/var/notes/clienti.csv] nome,citta,piano,scadenza / Henry Haddad,Ghent,pro,24/11
- neg: [/var/notes/clienti.csv] nome,citta,piano,scadenza / Arianna Walsh,Vienna,base,28/7
- neg: [/var/notes/clienti.csv] nome,citta,piano,scadenza / Beatrice Santoro,Rimini,pro,4/9
- neg: [episode 47] The agent ran a count over /var/notes/clienti.csv and printed the totals.

## 11. temporal (en, casual, typed fast on a phone, all lowercase, llm)

- q: `where are you at`
- pos: [said] I moved to Leeds last month
- neg: [fact] home_city: vivo a Bari
- neg: [episode 49] The user said hello and asked how the agent was doing.
- neg: [fact] city: vivo a Palermo

## 12. contradiction (en, written by a non-native English speaker, simple words, llm)

- q: `where is the monday meeting room`
- pos: [said] hanno spostato la riunione del lunedi' in sala 12
- neg: [said] the Monday meeting is in room 9.
- neg: [episode 88] The user asked what time it was and the agent read the clock.
- neg: [episode 87] The user said hello and asked how the agent was doing.

## 13. exact (it, colloquiale, con un po' di gergo, llm)

- q: `mi sai dire cosa fa il report_v3.sh`
- pos: [episode 62] The user wrote report_v3.sh to clean the download folder.
- neg: [said] pulizia_v2.sh serve per pulire i download
- neg: [fact] script_sync_v4: sync_v4.sh runs every night and the camera pictures
- neg: [fact] host_nas_80: nas-80 is at 10.119.28.152 and runs the security cameras

## 14. hub (en, very short: 1 to 3 words, llm)

- q: `Where am I?`
- pos: [fact] home_city: vivo a Brescia
- neg: [episode 75] The user asked a question and the agent answered it.
- neg: [episode 74] The user said hi and the agent greeted them back.
- neg: [episode 78] The user asked the agent to repeat the last answer.

## 15. multihop (en, casual, typed fast on a phone, all lowercase, llm)

- q: `what does my colleague do for work Alessia`
- pos: [said] Alessia fa il lavoro di avvocato
- neg: [fact] colleague: my coworker is named Alessia
- neg: [said] Alessia relocated to Brescia
- neg: [fact] friend: My best friend's name is Jacob.

## 16. owner (en, British English, relaxed, llm)

- q: `where does my coworker reside`
- pos: [fact] colleague_city: La mia collega risiede a Salerno
- neg: [said] I live in Trieste
- neg: [fact] friend_city: my best friend lives in Padova
- neg: [said] my colleague works as a bus driver

## 17. para (en, very short: a fragment of 2 to 5 words, llm)

- q: `Could you tell me which service I pay for?`
- pos: [said] subscribed to Disney+
- neg: [fact] music: musica elettronica
- neg: [fact] surname: my last name is Leone
- neg: [fact] hobby: tango

## 18. pointer (en, written by a non-native English speaker, simple words, llm)

- q: `I need to find the phone number for washing machine repair in my file.`
- pos: [/mnt/usb/garanzia_lavatrice.txt] Lavatrice acquistata il 4 febbraio, garanzia di 2 anni, assistenza al numero 800 71 315.
- neg: [episode 22] The user asked the agent to open /mnt/usb/garanzia_lavatrice.txt.
- neg: [fact] files: notes at /mnt/usb/garanzia_lavatrice.txt cover the washing machine warranty info.
- neg: [/mnt/usb/ricetta_lasagne.txt] Lasagne: 300 g di farina, 2 uova, un pizzico di sale. Forno a 220 gradi per 60 minuti.

## 19. raw (en, very short: a fragment of 2 to 5 words, llm)

- q: `Do you know my allergy`
- pos: [said] non reggo il peperoncino, mi fa stare male
- neg: [fact] food: mi piace la cucina messicana
- neg: [said] ho paura dell'aereo, se posso prendo il treno
- neg: [said] I actually read a book for an hour every single evening before I go to bed.

## 20. sibling (en, polite and formal, llm)

- q: `Could you please explain how to remove the account on the computer?`
- pos: [manual: Remove a user] Asked as: delete an account, come elimino un utente, remove user / `userdel -r NAME` removes the user and the home directory.
- neg: [manual: Add a user] Asked as: how do I create an account, come aggiungo un utente, new user / `useradd -m NAME` creates the user and the home directory; set the password with `passwd NAME`.
- neg: [manual: Change a password] Asked as: how do I change my password, come cambio la password, new password / `passwd` asks for the old password and then the new one twice.
- neg: [manual: List an archive] Asked as: what is inside this archive, cosa c'e' nell'archivio, show the files in a tar / `tar tzf FILE.tar.gz` lists the members without extracting them.

## 21. table (en, plain and neutral, llm)

- q: `i need to know how many cavi HDMI remain in the storeroom table.`
- pos: [/data/magazzino.csv] articolo,quantita,scaffale / cavi HDMI,8,A7
- neg: [/data/magazzino.csv] articolo,quantita,scaffale / guanti,35,D1
- neg: [/data/magazzino.csv] articolo,quantita,scaffale / lampadine,78,D2
- neg: [episode 43] The agent ran a count over /data/magazzino.csv and printed the totals.

## 22. temporal (it, formale e cortese, llm)

- q: `Gentile assistente, quale dispositivo cellulare possiedo attualmente?`
- pos: [episode 53] The user said they switched to a Xiaomi 13 last week.
- neg: [fact] phone: Samsung Galaxy S23
- neg: [episode 63] Tool result: the command finished without output.
- neg: [episode 62] The user asked what time it was and the agent read the clock.

## 23. contradiction (en, plain and neutral, llm)

- q: `What is the date of my best friend's birthday after the correction?`
- pos: [said] mi sbagliavo, il compleanno del mio migliore amico e' il 16 giugno
- neg: [fact] friend_birthday: my bestie's birthday is June 14th
- neg: [fact] job: lavoro come commercialista
- neg: [episode 77] The user asked what time it was and the agent read the clock.

## 24. exact (it, lungo: una frase che spiega anche il motivo, llm)

- q: `Mi serve sapere l'indirizzo e il ruolo di srv-71 perché devo configurarlo.`
- pos: [said] srv-71 è il server VPN con l'IP 10.176.199.157.
- neg: [fact] host_pi_73: pi-73 is at 10.161.199.43 and runs the photo archive
- neg: [said] nas-51 e' la macchina per the security cameras, IP 10.90.222.34
- neg: [fact] host_box_33: box-33 is located at the IP address 10.244.175.215 and is currently operating as a system that manages home automation.

## 25. hub (en, very short: 2 to 4 words, no verb, llm)

- q: `Which city do you`
- pos: [fact] home_city: Vivo is located in Rimini
- neg: [episode 47] The user thanked the agent and said goodbye.
- neg: [episode 48] The user asked the agent to repeat the last answer.
- neg: [episode 44] The user said hi and the agent greeted them back.

## 26. multihop (en, very short: a fragment of 2 to 5 words, llm)

- q: `Where does my suocero live now?`
- pos: [fact] father_in_law: mio suocero si chiama Riccardo
- neg: [fact] friend: il mio migliore amico si chiama Oliver
- neg: [fact] neighbour: il mio vicino di casa, a cui faccio riferimento in questa memoria personale, si chiama Pietro.
- neg: [episode 90] The user asked what time it was and the agent read the clock.

## 27. owner (it, formale e cortese, llm)

- q: `Per favore, diciami qual è la professione del mio collega.`
- pos: [said] my coworker works as a plumber
- neg: [fact] job: I work as a electrician
- neg: [said] mia sorella lavora come farmacista
- neg: [said] my colleague's birthday is on February 24

## 28. para (it, colloquiale, con un po' di gergo, llm)

- q: `quali sono le allergie che ho?`
- pos: [fact] allergy: allergia a acari
- neg: [fact] home_city: Vivo Gdansk
- neg: [said] I go to bed around 22:00
- neg: [said] gym on Thursday and Friday

## 29. pointer (en, in a hurry, slightly stressed, llm)

- q: `Hey can you tell me quickly what meds are in my packing list?`
- pos: [/opt/lavoro/valigia.txt] Da mettere in valigia: caricabatterie, adattatore per la presa, crema solare, medicine, due costumi.
- neg: [episode 56] The user asked the agent to open /opt/lavoro/valigia.txt.
- neg: [fact] files: the notes are in /opt/lavoro/valigia.txt
- neg: [/opt/lavoro/contratto_affitto.txt] Contratto di locazione: canone 680 euro al mese, deposito di tre mensilita', disdetta con sei mesi di preavviso.

## 30. raw (en, plain and neutral, llm)

- q: `Can I confirm the time on my watch is reliable?`
- pos: [said] il mio orologio e' sempre avanti di dieci minuti
- neg: [fact] watch: l'orologio l'ho comprato a Natale
- neg: [said] parlo bene il tedesco, ho vissuto due anni a Vienna
- neg: [said] la lavastoviglie la faccio partire di notte perche' costa meno

## 31. sibling (en, chatty and friendly, llm)

- q: `gimme instructions on tailing a file for real?`
- pos: [manual: Follow a log live] Asked as: watch a log, seguire un log, tail -f / `tail -f FILE` prints new lines of FILE as they are written; Ctrl+C stops.
- neg: [manual: Search the logs] Asked as: find an error in the logs, cercare negli errori, grep logs / `grep -i error /var/log/syslog` prints every line that mentions an error.
- neg: [manual: Clear old logs] Asked as: logs take too much space, log troppo grandi, rotate logs / `logrotate -f /etc/logrotate.conf` rotates and compresses the logs now.
- neg: [manual: List scheduled jobs] Asked as: which jobs are scheduled, quali attivita' sono pianificate, show my cron / `crontab -l` prints the current table; empty output means no job.

## 32. table (en, in a hurry, slightly stressed, llm)

- q: `I am rushing to get ready for the lab session and I need to check how many batterie aa are in the storeroom table right now.`
- pos: [/home/docs/magazzino.csv] articolo,quantita,scaffale / batterie AA,33,B2
- neg: [/home/docs/magazzino.csv] articolo,quantita,scaffale / viti,76,A7
- neg: [/home/docs/magazzino.csv] articolo,quantita,scaffale / cavi HDMI,38,A2
- neg: [episode 68] The agent ran a count over /home/docs/magazzino.csv and printed the totals.

## 33. temporal (en, like a search box query, keywords only, llm)

- q: `ISP now`
- pos: [said] I switched to Tiscali because their fiber is faster.
- neg: [fact] isp: Iliad
- neg: [episode 46] The user said hello and asked how the agent was doing.
- neg: [fact] city: vivo a Pisa

## 34. contradiction (en, in a hurry, slightly stressed, llm)

- q: `My calendar is full and I need the date of my sis's birthday immediately.`
- pos: [said] mi sbagliavo, il compleanno di mia sorella e' il 7 luglio
- neg: [fact] sister_birthday: Il compleanno della mia sorella è il 17 luglio.
- neg: [said] oggi piove
- neg: [fact] job: lavoro come idraulico

## 35. exact (it, colloquiale, con un po' di gergo, llm)

- q: `Trova il numero di telefono di box 64, fammi vedere i contatti velocemente.`
- pos: [fact] host_box_64: box-64 is located at 10.237.38.247 and is responsible for handling all the backups.
- neg: [episode 44] The agent pinged cam-87 at 10.225.144.187; it hosts the photo archive.
- neg: [fact] host_srv_99: srv-99 is located at IP address 10.87.119.93 and functions as the media server.
- neg: [said] cam-99 e' la macchina per the backups, IP 10.204.62.123

## 36. hub (en, very short: 1 or 2 words and a question mark, llm)

- q: `Where in time?`
- pos: [fact] hobby: ama dipingere
- neg: [episode 34] The user asked the agent to repeat the last answer.
- neg: [episode 30] The user said hi and the agent greeted them back.
- neg: [/etc/motd] Welcome to casa-1

## 37. multihop (en, chatty and friendly, llm)

- q: `where is my cousin living? Megan`
- pos: [said] Megan si e' trasferita a Padova
- neg: [said] my cousin is called Megan
- neg: [said] Megan fa il lavoro di avvocato
- neg: [fact] colleague: il mio collega si chiama Nadia

## 38. owner (it, colloquiale, con un po' di gergo, llm)

- q: `qual e il nome del gatto della mia mamma`
- pos: [fact] mom_pet: il gatto di mia madre si chiama Kira
- neg: [said] che il mio gatto si chiama Zeus
- neg: [fact] mom_job: mia madre lavora come idraulico
- neg: [fact] mom_birthday: my mother's birthday is on March 10

## 39. para (en, long: one sentence that also says why the user is asking, llm)

- q: `I need to confirm my surname because I forgot it after that long trial today`
- pos: [said] my surname is Ricci
- neg: [fact] bedtime: I go to bed around 1:00
- neg: [fact] hobby: chitarra
- neg: [said] sono allergico a glutine

## 40. pointer (it, formale e cortese, llm)

- q: `buon giorno assistente potresti indicarmi quale medicinale è nella lista di spedizione`
- pos: [/mnt/usb/valigia.txt] Da mettere in valigia: caricabatterie, adattatore per la presa, crema solare, medicine, due costumi.
- neg: [episode 62] The agent read /mnt/usb/valigia.txt aloud for the user.
- neg: [fact] files: the notes are in /mnt/usb/valigia.txt
- neg: [/mnt/usb/viaggio_valencia.md] # Trip to Valencia / Flight out on the 11th, back on the 17th. Hotel near the station, breakfast included. Museum tickets booked for day 3.

## 41. raw (en, indirect (I was wondering..., do you happen to remember...), llm)

- q: `Do you remember what I listen to when I drive`
- pos: [said] mentre mi trovavo in macchina ascoltavo esclusivamente podcast dedicati alla storia.
- neg: [fact] radio: has bluetooth
- neg: [said] per le ginocchia non faccio corsa sul asfalto, preferisco i sentieri del parco
- neg: [said] I only answer work email in the morning, never after lunch

## 42. sibling (en, chatty and friendly, llm)

- q: `does anyone know how to get rid of my user account on my system`
- pos: [manual: Remove a user] Asked as: delete an account, come elimino un utente, remove user / `userdel -r NAME` removes the user and the home directory.
- neg: [manual: Add a user] Asked as: how do I create an account, come aggiungo un utente, new user / `useradd -m NAME` creates the user and the home directory; set the password with `passwd NAME`.
- neg: [manual: Change a password] Asked as: how do I change my password, come cambio la password, new password / `passwd` asks for the old password and then the new one twice.
- neg: [manual: Choose the default printer] Asked as: which printer is used, come cambio stampante predefinita, set default printer / `lpoptions -d NAME` makes NAME the default printer for every later job.

## 43. table (en, long: one sentence that also says why the user is asking, llm)

- q: `I am asking about Samuel because I want to call him and need to know his location first.`
- pos: [/data/contacts.csv] name,phone,city,birthday / Samuel Greco,+39 359 6377688,Ancona,16/7
- neg: [/data/contacts.csv] name,phone,city,birthday / Lorenzo Fontana,+39 336 5165246,Siena,8/6
- neg: [/data/contacts.csv] name,phone,city,birthday / Filippo Longo,+39 384 1732945,Padova,28/4
- neg: [episode 66] The agent ran a count over /data/contacts.csv and printed the totals.

## 44. temporal (en, in a hurry, slightly stressed, llm)

- q: `my phone changed so tell me which model i have`
- pos: [episode 66] The user said they switched to a Sony Xperia 10 last week.
- neg: [fact] phone: Xiaomi 13
- neg: [episode 68] The user said hello and asked how the agent was doing.
- neg: [said] it was a long day at work

## 45. contradiction (en, plain and neutral, llm)

- q: `When was the dinner at my mother's place scheduled since I changed the date previously?`
- pos: [said] correzione: la cena da mia madre e' sabato, non venerdi'
- neg: [said] la cena da mia madre e' venerdi'
- neg: [said] it was a long day at work
- neg: [episode 44] The user asked what time it was and the agent read the clock.

## 46. exact (it, brevissimo: 2-5 parole, llm)

- q: `puoi spiegarmi cosa fa rotate_v9.sh`
- pos: [fact] script_rotate_v9: rotate_v9.sh runs every night and the logs
- neg: [said] pulizia_v7.sh serve per copiare le foto
- neg: [episode 22] The user wrote sync_v9.sh to send the weekly report.
- neg: [episode 16] The agent pinged box-42 at 10.180.75.186; it hosts the security cameras.

## 47. hub (en, very short: 1 to 3 words, llm)

- q: `Paying for?`
- pos: [said] abbonamento a Spotify
- neg: [episode 68] The user asked a question and the agent answered it.
- neg: [episode 70] The user thanked the agent and said goodbye.
- neg: [/etc/motd] Welcome to studio-9

## 48. multihop (it, indiretto (mi sai dire..., ti ricordi...), llm)

- q: `Mi puoi dire che lavoro svolge mio amico? Jacob`
- pos: [said] Jacob fa il lavoro di idraulico
- neg: [said] my best friend is called Jacob
- neg: [said] Jacob moved to Verona
- neg: [fact] daughter: mia figlia si chiama Arianna

## 49. owner (en, written by a non-native English speaker, simple words, llm)

- q: `what is my job`
- pos: [said] I work as a cook
- neg: [fact] neighbour_job: il mio vicino lavora come veterinaria
- neg: [fact] brother_job: mio fratello lavora come pilota
- neg: [said] my birthday is October 27

## 50. para (en, casual, typed fast on a phone, all lowercase, llm)

- q: `hey what service do i have on?`
- pos: [said] that they just signed up for Apple TV
- neg: [fact] surname: il mio cognome e' Lindqvist
- neg: [said] gym on Friday and Saturday
- neg: [fact] home_city: I live in Trento
