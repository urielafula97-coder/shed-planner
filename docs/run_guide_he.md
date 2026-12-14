# מדריך הפעלה והגשה (למתחילים)

## 1. התקנות חד-פעמיות (Windows)
פתחו את PowerShell (חיפוש בתפריט התחל: "PowerShell") והריצו, שורה אחרי שורה:

```powershell
winget install --id Git.Git -e
winget install --id GitHub.cli -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
סגרו את PowerShell ופתחו אותו מחדש.

## 2. מפתח API חינמי (Gemini)
1. היכנסו ל-https://aistudio.google.com/apikey עם חשבון Google.
2. לחצו Create API key והעתיקו את המפתח.
3. בתיקיית הפרויקט, העתיקו את הקובץ `.env.example` לקובץ חדש בשם `.env`.
4. פתחו את `.env` בעורך (VS Code או Notepad) והדביקו את המפתח במקום `put-your-key-here`.

הקובץ `.env` לא נשלח ל-GitHub (הוא ב-`.gitignore`), כך שהמפתח נשאר אצלכם.

## 3. בדיקת החיבור למודל
```powershell
uv run shed-planner-check
```
אם הכול תקין, יודפס `OK, the model answered: OK`. אחרת תודפס השגיאה המלאה מ-Google.

## 4. הרצה
בתוך תיקיית הפרויקט:
```powershell
uv sync
uv run shed-planner
```
פתחו בדפדפן את הכתובת שמודפסת (בדרך כלל http://127.0.0.1:7860).

בדיקות:
```powershell
uv run pytest
uv run python evals/run_eval.py
```
הפקודה הראשונה בודקת את הקוד בלי AI. השנייה בודקת את ה-AI עם המפתח שלכם, ומדפיסה כמה מקרים עברו.

## 5. העלאה ל-GitHub
1. פתחו חשבון ב-https://github.com וצרו מאגר ריק חדש בשם `shed-planner` (בלי README).
2. בתיקיית הפרויקט:
```powershell
git config --global user.name "השם שלכם"
git config --global user.email "המייל שלכם ב-GitHub"
git rebase -r --root --exec "git commit --amend --no-edit --reset-author"
gh auth login
git remote add origin https://github.com/<שם-המשתמש>/shed-planner.git
git push -u origin main
```
השורה עם `rebase` מעדכנת את כל ה-commits כך שיופיעו על שמכם (כרגע הם רשומים על שם זמני).

## 6. עדכון מחירים אמיתיים
המחירים בקטלוג הם הערכה. כדי לעדכן: בקשו הצעת מחיר מספק פאנלים, ושנו את השדה `price` של כל פריט בקובץ `knowledge/catalog.json`. בסיום שנו את `"_price_source": "estimate"` ל-`"supplier"`.
