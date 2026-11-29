# Tool-call data v2: samples for review (T95)

30 EVAL items and 30 TRAIN records drawn at random (seed 5), round-robin over the classes. EVAL: the scored
message, its label (`expect`: accepted first calls, '-' = an answer without a tool is also right, empty = no tool is the
only right answer; `args`: '=' exact, '~' contains), earlier turns if any. TRAIN: the conversation in the order the model
sees it; the last assistant output is the target. src: hand (written by hand), llm (the local model's rewrite or answer),
rule (a template with rule noise). judge: the label check of the local model (yes / no / not judged).

## EVAL

1. **ask_user** (test, llm, rewrite, en, judge True)
   - message: `Could you please execute the script at your earliest convenience?`
   - expect: `(no tool)` args `{}`

2. **chained** (dev, llm, rewrite, it, judge True)
   - message: `potresti per favore scrivere la memoria libera in /tmp/oggi.txt dato che devo controllare gli spazi disponibili`
   - expect: `meminfo|cat /proc/meminfo` args `{}` seq `['write_file /tmp/oggi.txt']`

3. **code_python** (test, llm, rewrite, en, judge True)
   - message: `What is 7**39?`
   - expect: `run_code` args `{"code": "~7**39|pow(7"}`

4. **code_wasm** (dev, llm, rewrite, it, judge True)
   - message: `ordinaci /notes/elenco.txt con sort`
   - expect: `run_wasm` args `{"path": "~sort"}`

5. **correction** (test, hand, spoken, en, judge True)
   - message: `set the keyboard to it uh no sorry to us`
   - expect: `set_setting` args `{"key": "=keyboard", "value": "=us"}`

6. **files_read** (dev, llm, rewrite, en, judge True)
   - message: `list /notes/vuota`
   - expect: `ls` args `{"path": "=/notes/vuota"}`

7. **files_rm** (test, llm, rewrite, en, judge True)
   - message: `delete /notes/vuota`
   - expect: `rm` args `{"path": "=/notes/vuota"}`

8. **files_write** (test, llm, rewrite, en, judge True)
   - message: `would you please create the directory /home/user/old?`
   - expect: `mkdir` args `{"path": "=/home/user/old"}`

9. **indirect** (dev, llm, rewrite, it, judge True)
   - message: `Mi potresti dire come attivarò la tastiera italiana?`
   - expect: `set_setting` args `{"key": "=keyboard", "value": "=it"}`

10. **known_fail** (test, llm, rewrite, it, judge True)
   - message: `Mi puoi dire quanto spazio resta nel disco?`
   - expect: `cat /proc/devices|cat /sys/class/block|ls /sys/class/block|-` args `{}`

11. **log** (dev, llm, rewrite, en, judge True)
   - message: `Log errors?`
   - expect: `read_log|cat /proc/kmsg` args `{}`

12. **long_noisy** (dev, llm, rewrite, it, judge True)
   - message: `Controlla cosa c'è scritto nel file di registro perché devo ultimare la mia relazione per lunedì e ho bisogno dei dati.`
   - expect: `read_log|cat /proc/kmsg` args `{}`

13. **malformed_args** (dev, llm, rewrite, en, judge True)
   - message: `save in /notes/risultato.txt: x = {1, 2}`
   - expect: `write_file` args `{"path": "=/notes/risultato.txt", "content": "~x = {1"}`

14. **memory** (dev, llm, rewrite, en, judge True)
   - message: `I work as a plumber so please note that detail for my profile.`
   - expect: `remember` args `{"value": "~plumber"}`

15. **mixed_lang** (test, llm, rewrite, mix, judge True)
   - message: `Can you give me the last 15 righe del log of the file?`
   - expect: `read_log` args `{"n": "=15"}`

16. **multi_step** (dev, llm, rewrite, it, judge True)
   - message: `Mi sai dire come creare la cartella /home/user/ricette e il file note.txt all'interno scrivendo riunione alle 15 in sala blu?`
   - expect: `mkdir` args `{"path": "=/home/user/ricette"}` seq `['write_file /home/user/ricette/note.txt']`

17. **multi_turn** (test, llm, rewrite, it, judge True)
   - earlier: `leggi /etc/hostname` -> cat({"path": "/etc/hostname"})
   - message: `Copia il contenuto di lab-01 nel file /home/user/domande.txt poiché serve come esempio per l'esercizio`
   - expect: `write_file` args `{"path": "=/home/user/domande.txt"}`

18. **near_tie** (test, llm, rewrite, it, judge True)
   - message: `mi chiedi di verificare nelle note se ci sono dati sul dentista`
   - expect: `recall|run_wasm` args `{}`

19. **no_tool** (dev, llm, rewrite, en, judge True)
   - message: `What is a language model exactly?`
   - expect: `(no tool)` args `{}`

20. **power** (test, llm, rewrite, en, judge True)
   - message: `Please turn off the system now right away`
   - expect: `poweroff` args `{}`

21. **risky_yn** (dev, llm, rewrite, it, judge True)
   - message: `Cancella e scrivi una riga vuota in /home/user/bozza.txt`
   - expect: `write_file` args `{"path": "=/home/user/bozza.txt"}`

22. **settings_agent** (dev, llm, rewrite, it, judge True)
   - message: `Controlla e lavora con 6 core`
   - expect: `set_setting` args `{"key": "=cores", "value": "=6"}`

23. **settings_shell** (test, llm, rewrite, en, judge True)
   - message: `enable wifi`
   - expect: `(no tool)` args `{}`

24. **slot_answer** (dev, llm, rewrite, it, judge True)
   - message: `dove abito io da quando vivo qui`
   - expect: `recall|-` args `{}` answer_has `['trento']`

25. **sysinfo** (test, llm, rewrite, it, judge True)
   - message: `Vedi quanti core tira quel processore?`
   - expect: `cpuinfo|list_cores|cat /proc/cpuinfo|cat /sys/devices/system/cpu|ls /sys/devices/system/cpu` args `{}`

26. **typo** (dev, llm, rewrite, en, judge True)
   - message: `Turn off poerr off the system plese`
   - expect: `poweroff` args `{}`

27. **unix_tree** (dev, llm, rewrite, en, judge True)
   - message: `Is vda read only please`
   - expect: `cat /sys/class/block/vda|ls /sys/class/block` args `{}`

28. **ask_user** (test, hand, colloquial, it, judge True)
   - message: `scrivi 'na cosa nel file`
   - expect: `(no tool)` args `{}`

29. **chained** (test, llm, rewrite, it, judge True)
   - message: `mi sai dire cosa contiene la directory /home/user e leggere per me il documento che si trova prima?`
   - expect: `ls` args `{"path": "=/home/user"}` seq `['cat /home/user']`

30. **code_python** (dev, llm, rewrite, en, judge True)
   - message: `Calculate 22% of 8938 in python code`
   - expect: `run_code` args `{"code": "~8938"}`

## TRAIN

1. **after_result** / call (rule, en)
   - memory slot: sister_name: Daniel; user_name: Daniel; dog_name: Nuvola; city: Catania; job: pilota; lucky_number: 73
   - user: `make a directory /home/user/backup`
   - call: `mkdir({"path": "/home/user/backup"})` **(target)**

2. **ask_user** / answer (rule, it)
   - user: `allora, cambia quel numero, grazie mille`
   - answer: Quale numero, in quale file o impostazione, e a che valore?

3. **chained** / next_call (rule, it)
   - user: `scrivi la memoria libera in /notes/verbale.txt`
   - call: `meminfo({})` -> `MemTotal:       16777216 kB / MemFree:        4036390 kB / MemAvailable:   4100536 kB / `
   - call: `write_file({"path": "/notes/verbale.txt", "content": "MemFree:        4036390 kB"})` **(target)**

4. **code_python** / call (rule, it)
   - user: `fibonacci fino al termine 11, in python`
   - call: `run_code({"code": "a, b = 0, 1\nfor _ in range(11):\n    print(a)\n    a, b = b, a + b"})` **(target)**

5. **code_wasm** / call (rule, en)
   - user: `count the lines of /opt/data/contacts_old.txt with wc`
   - call: `run_wasm({"path": "wc", "args": "-l /opt/data/contacts_old.txt"})` **(target)**

6. **correction** / call (llm, it)
   - memory slot: dog_name: Nuvola; hobby: scacchi; job: infermiera; user_name: Gabriele
   - user: `ultime 5 righe del log`
   - call: `read_log({"n": "5"})` -> `[  340.623] A user: ciao / [  343.310] I net: no driver / [  340.869] A answer (12 tok) / [  346.597] E wasm: fuel exhausted / [`
   - answer: Ecco le righe.
   - user: `fammi vedere 10 righe`
   - call: `read_log({"n": "10"})` **(target)**

7. **declined** / conf_declined (rule, en)
   - user: `write dentista martedì in the file /notes/2025/lista.md`
   - call: `write_file({"path": "/notes/2025/lista.md", "content": "dentista martedì"})` -> `NOT RUN: the user declined this call. Nothing was changed. Do not call it again; tell the user it was not done.`
   - answer: OK, nothing was changed.

8. **files_read** / call (rule, en)
   - user: `cat /home/user/shopping list.csv`
   - call: `cat({"path": "/home/user/shopping list.csv"})` **(target)**

9. **files_rm** / call (rule, it)
   - memory slot: city: Praga; dog_name: Nuvola
   - user: `cancella /notes/serie tv.md`
   - call: `rm({"path": "/notes/serie tv.md"})` **(target)**

10. **files_write** / call (rule, it)
   - user: `crea la directory /tmp/music`
   - call: `mkdir({"path": "/tmp/music"})` **(target)**

11. **indirect** / call (llm, en)
   - memory slot: sister_name: Beatrice; hobby: chitarra; user_name: Nicola; city: Bergamo; job: grafica
   - user: `Please retrieve the contents of /home/user/docs/budget.json since I cannot recall what I entered.`
   - call: `cat({"path": "/home/user/docs/budget.json"})` **(target)**

12. **known_fail** / next_call (rule, en)
   - memory slot: city: Catania; lucky_number: 49
   - user: `copy /home/user/code/esercizi.txt to /home/user/code/copia_esercizi.txt`
   - call: `cat({"path": "/home/user/code/esercizi.txt"})` -> `empty`
   - call: `write_file({"path": "/home/user/code/copia_esercizi.txt", "content": "empty"})` **(target)**

13. **log** / call (rule, en)
   - memory slot: lucky_number: 20; hobby: chitarra; dog_name: Oreo
   - user: `hi, last 30 lines of the krnel log when you can`
   - call: `read_log({"n": "30"})` **(target)**

14. **long_noisy** / call (rule, en)
   - user: `i just finished cooking and finally sat down at the computer, get rid of /home/user/vuota thanks in advance`
   - call: `rm({"path": "/home/user/vuota"})` **(target)**

15. **malformed_args** / call (rule, en)
   - memory slot: hobby: chitarra; sister_name: Federica; city: Oslo; favourite_food: sushi
   - user: `read '/notes/quick note.txt'`
   - call: `cat({"path": "/notes/quick note.txt"})` **(target)**

16. **memory** / call (rule, it)
   - memory slot: lucky_number: 43; hobby: giardinaggio; sister_name: Daniel; city: Pisa
   - user: `tieni a mente che mia sorella si chiama Federica`
   - call: `remember({"key": "sister_name", "value": "Federica"})` **(target)**

17. **mixed_lang** / call (rule, mix)
   - memory slot: user_name: Alessia; favourite_food: sushi; job: fisioterapista; hobby: chitarra
   - user: `delete il file /home/user/musica/scadenze.json`
   - call: `rm({"path": "/home/user/musica/scadenze.json"})` **(target)**

18. **multi_step** / call (rule, it)
   - memory slot: hobby: scacchi; lucky_number: 23; user_name: Hugo; job: cuoco; city: Bergamo
   - user: `leggi /tmp/piano_studio.md e salvane una coppia in /tmp/piano_studio.bak`
   - call: `cat({"path": "/tmp/piano_studio.md"})` **(target)**

19. **multi_turn** / call (rule, it)
   - memory slot: job: grafica; user_name: Pietro; sister_name: Lars; dog_name: Oreo; favourite_food: gnocchi
   - user: `leggi /srv/data/vocabolario.json`
   - call: `cat({"path": "/srv/data/vocabolario.json"})` -> `empty`
   - answer: Ecco il contenuto di /srv/data/vocabolario.json: / empty
   - user: `copialo in /home/user/docs/pensieri.txt`
   - call: `write_file({"path": "/home/user/docs/pensieri.txt", "content": "empty"})` **(target)**

20. **near_tie** / call (rule, en)
   - memory slot: user_name: Rahul; city: Bergamo; dog_name: Pepe; hobby: chitarra; job: avvocato; favourite_food: curry
   - user: `search my notes for vacanze, thank you`
   - call: `recall({"query": "vacanze"})` **(target)**

21. **no_tool** / answer (llm, en)
   - memory slot: job: cuoco; hobby: scacchi; city: Porto; favourite_food: curry; sister_name: Lars
   - user: `Which composer wrote the score for Star Wars that is often considered a masterpiece`
   - answer: John Williams composed the iconic score for Star Wars, which is widely regarded as a masterpiece of film music. His work defined the sound of the franchise and remains influential in cinema history.

22. **power** / call (rule, it)
   - memory slot: dog_name: Zeus; favourite_food: tiramisu'
   - user: `ciao, spegnimenot per favore`
   - call: `poweroff({})` **(target)**

23. **risky_yn** / call (rule, en)
   - user: `overwrite /tmp/letture-estate.md with the word empty`
   - call: `write_file({"path": "/tmp/letture-estate.md", "content": "empty"})` **(target)**

24. **settings_agent** / call (rule, en)
   - memory slot: favourite_food: lasagne; sister_name: Jacob; dog_name: Pepe; job: autista di autobus; user_name: Arianna; city: Porto
   - user: `quick one: channge the sampling temperature to 1 please`
   - call: `set_setting({"key": "temperature", "value": "1"})` **(target)**

25. **settings_shell** / answer (rule, en)
   - memory slot: job: grafica; dog_name: Waffle
   - user: `no speculative drafts, it's urgent`
   - answer: That setting is not mine to change. Use `!set spec off`.

26. **slot_answer** / answer (rule, it)
   - memory slot: job: avvocato; dentist: dott. Santoro; favourite_food: sushi; birthday: 24 maggio; user_name: Martina; city: Cagliari; dog_name: Oreo
   - user: `quando è il mio compleanno`
   - answer: Il tuo compleanno è il 24 maggio.

27. **sysinfo** / call (rule, it)
   - user: `dai, quanya memoria e occupata?`
   - call: `meminfo({})` **(target)**

28. **typo** / call (rule, en)
   - user: `turn the mahcine off`
   - call: `poweroff({})` **(target)**

29. **unix_tree** / call (rule, en)
   - memory slot: sister_name: Henry; lucky_number: 30; hobby: giardinaggio; city: Palermo; user_name: Matteo; favourite_food: lasagne
   - user: `how big is the disk? ok`
   - call: `cat({"path": "/sys/class/block/vda/size"})` **(target)**

30. **after_result** / call (rule, en)
   - memory slot: favourite_food: pizza bianca; lucky_number: 2; user_name: Nicola; sister_name: Megan; hobby: chitarra; dog_name: Oreo
   - user: `average of 4, 65, 26, use python`
   - call: `run_code({"code": "print(sum([4, 65, 26]) / 3)"})` **(target)**
