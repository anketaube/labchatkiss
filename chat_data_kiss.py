# 🧠 Lade oder erstelle den Vektorindex (nur lokal, ohne GitHub)
@st.cache_data
def load_or_create_index():
    index_path = "dnblab_index.json"
    
    # ✅ Wenn Index existiert, lade ihn
    if os.path.exists(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            st.info("✅ Vektorindex erfolgreich geladen (aus Datei).")
            return data
        except Exception as e:
            st.warning(f"⚠️ Fehler beim Laden des Index: {e}. Erstelle neuen Index.")
    
    # ❌ Wenn Index fehlt, erstelle ihn
    st.info("🔍 Index nicht gefunden. Erstelle neuen Index aus DNBLab_FAQ.xlsx...")
    
    # 📥 Lade die FAQ-Datei von GitHub
    url = "https://github.com/anketaube/labchatkiss/raw/main/DNBLab_FAQ.xlsx"
    response = requests.get(url)
    response.raise_for_status()
    df = pd.read_excel(BytesIO(response.content))

    # 🔍 Prüfe Spalten
    required_columns = ['Frage', 'Antwort']
    for col in required_columns:
        if col not in df.columns:
            st.error(f"❌ Fehlende Spalte in der Excel-Datei: {col}")
            return {"documents": []}

    # 🔍 Bereinige Daten
    df['Frage'] = df['Frage'].astype(str).fillna("")
    df['Antwort'] = df['Antwort'].astype(str).fillna("")

    st.info(f"✅ FAQ-Datei geladen: {len(df)} Zeilen.")

    # 🧠 Erstelle Index
    model = SentenceTransformer('all-MiniLM-L6-v2')
    documents = []
    failed = 0

    for idx, row in df.iterrows():
        question = row['Frage'].strip()
        answer = row['Antwort'].strip()

        if not answer:
            failed += 1
            continue

        text = f"Frage: {question}\nAntwort: {answer}"
        try:
            embedding = model.encode(text).tolist()
            documents.append({
                "id": str(idx),
                "text": text,
                "metadata": {
                    "question": question,
                    "answer": answer
                },
                "embedding": embedding
            })
        except Exception as e:
            st.warning(f"⚠️ Fehler beim Verarbeiten von Zeile {idx}: {e}")
            failed += 1
            continue

    st.info(f"✅ Neuer Vektorindex erstellt: {len(documents)} Dokumente. {failed} fehlgeschlagen.")

    # 📥 Speichere Index
    index_data = {"documents": documents}
    try:
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        st.info(f"✅ Index wurde gespeichert: {index_path}")
    except Exception as e:
        st.error(f"❌ Fehler beim Speichern des Index: {e}")

    return index_data
