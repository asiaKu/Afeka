# Attacks and Countermeasures Against a Key-Exchange System Based on the BB84 Quantum Encryption Protocol

פרויקט גמר · המחלקה להנדסת חשמל, מכללת אפקה
צוות: מעיין חמוי · ליאור נחמני · אסיה קוזנצוב · מנחה: ד"ר יואב ויצמן

## על הפרויקט

הדגמה של **התקפת סנוור גלאים** על פרוטוקול BB84 ושל **ההגנה** מפניה, על גבי ערכת ההוראה **Thorlabs EDU-QCRY1**. הערכה עובדת עם פולסי לייזר קלאסיים (לא פוטונים בודדים), ולכן זו **הדגמה אנלוגית**: אותו רצף פרוטוקול ואותו עיקרון התקפה, בעוצמות קלאסיות.

## מבנה המאגר

- **`software/`** — כל קוד ה-Python: הדמיית הפרוטוקול, הדמיית הסנוור וההגנה, ממשק ההדגמה והניתוח. ראו `software/README.md`.
- **`firmware/`** — סקיצות ה-Arduino של הבקרים (אליס, בוב, ואִיב). ראו `firmware/README.md`.

## מקור

[1] M. Stipčević, "Enhancing the security of the BB84 quantum key distribution protocol against detector-blinding attacks via the use of an active quantum entropy source in the receiving station," *Entropy*, vol. 25, no. 11, 1518, 2023. doi:10.3390/e25111518
