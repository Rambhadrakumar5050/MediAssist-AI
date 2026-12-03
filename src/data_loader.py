import os
import xml.etree.ElementTree as ET
import pandas as pd


def load_medquad(data_dir):

    records = []

    xml_files = []

    # ------------------------------------------------
    # First collect XML files
    # ------------------------------------------------

    print("Finding XML files...")

    for root, _, files in os.walk(data_dir):

        for filename in files:

            if filename.lower().endswith(".xml"):

                xml_files.append(
                    os.path.join(root, filename)
                )

    total_files = len(xml_files)

    print(f"Found {total_files} XML files.\n")

    # ------------------------------------------------
    # Process files
    # ------------------------------------------------

    processed = 0
    failed = 0
    empty_answers = 0

    for filepath in xml_files:

        try:

            tree = ET.parse(filepath)
            document = tree.getroot()

            document_id = document.get("id")
            source = document.get("source")
            url = document.get("url")

            focus_element = document.find("Focus")

            focus = ""

            if (
                focus_element is not None
                and focus_element.text
            ):

                focus = focus_element.text.strip()

            qa_pairs = document.find("QAPairs")

            if qa_pairs is None:

                processed += 1
                continue

            for qa_pair in qa_pairs.findall("QAPair"):

                question_element = qa_pair.find("Question")
                answer_element = qa_pair.find("Answer")

                if question_element is None:

                    continue

                question = (
                    question_element.text.strip()
                    if question_element.text
                    else ""
                )

                answer = (
                    answer_element.text.strip()
                    if answer_element is not None
                    and answer_element.text
                    else ""
                )

                # Ignore missing questions
                if not question:
                    continue

                # Ignore missing answers
                if not answer:

                    empty_answers += 1
                    continue

                records.append({
                    "document_id": document_id,
                    "source": source,
                    "url": url,
                    "focus": focus,
                    "qid": question_element.get("qid"),
                    "qtype": question_element.get("qtype"),
                    "question": question,
                    "answer": answer
                })

            processed += 1

            # ----------------------------------------
            # Progress every 500 files
            # ----------------------------------------

            if processed % 500 == 0:

                percentage = (
                    processed / total_files
                ) * 100

                print(
                    f"Processed {processed}/{total_files} "
                    f"({percentage:.1f}%) | "
                    f"QA pairs: {len(records)}"
                )

        except Exception as error:

            failed += 1

            print(
                f"\nError: {filepath}"
            )

            print(error)

    # ------------------------------------------------
    # Create DataFrame
    # ------------------------------------------------

    df = pd.DataFrame(records)

    print("\n======================================")
    print("       MedQuAD Loading Summary")
    print("======================================")

    print(
        f"XML files found       : {total_files}"
    )

    print(
        f"Successfully processed: {processed}"
    )

    print(
        f"Failed files          : {failed}"
    )

    print(
        f"Empty answers skipped : {empty_answers}"
    )

    print(
        f"Usable QA pairs       : {len(df)}"
    )

    print("======================================\n")

    return df