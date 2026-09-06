"""Write per-video suggested questions into each demo_metadata.json.

Four questions the video answers, chosen from the question bank to exercise
different retrieval paths, plus one the video does not cover so that the
abstention behaviour can be demonstrated in one click.

Run from the project root:  python set_suggestions.py
"""
import glob
import io
import json
import os
import sys

# reconfigure rather than rewrap. Building a new TextIOWrapper around
# sys.stdout.buffer orphans the previous wrapper, and when that one is
# collected it closes the buffer underneath the new one, so the second
# module in a process to do this kills stdout for both. reconfigure
# mutates in place and is safe to call any number of times.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SUGGESTIONS = {
    "easy_taco_soup_recipe": [
        "How much ground beef does the recipe use?",
        "Which two kinds of beans go into the soup?",
        "How long does the soup simmer, and at what heat?",
        "Which toppings does he put on the finished bowl?",
        "How many calories are in one serving of this soup?",
    ],
    "the_perfect_ice_cream_cake_recipe": [
        "How much all purpose flour is used, in cups and grams?",
        "Why must the cake use oil rather than butter?",
        "How many Oreos go into the middle layer?",
        "What are the three ingredients of the whipped cream frosting?",
        "How much does it cost to make this cake?",
    ],
    "artemis_ii_to_the_moon": [
        "Which four astronauts appear in the name cards?",
        "How tall is the SLS rocket, and from which launchpad does it fly?",
        "How fast does Orion enter the atmosphere?",
        "Where does Orion splash down, and how far from land?",
        "What do the astronauts eat during the ten days?",
    ],
    "how_ai_uses_our_drinking_water": [
        "Which expert is named on screen, and at which university does he work?",
        "How much water does Sam Altman say one ChatGPT interaction uses?",
        "How many queries use roughly 500 millilitres of water?",
        "What proportion of the water is lost to evaporation?",
        "How much water does a single Google search use?",
    ],
    "is_being_bilingual": [
        "Which academic is named on screen, and where does he work?",
        "Which study was the key breakthrough, and who led it?",
        "How much later did bilingual people develop dementia?",
        "What is cognitive reserve?",
        "Which language is the hardest for English speakers to learn?",
    ],
    "global_temperatures_could_break_heat_record": [
        "What does the banner say the Met Office called the planet?",
        "Which organisation produced the forecast?",
        "What record did the UK spring set, and over what period?",
        "What are UK farmers warning about?",
        "Which countries emit the most carbon dioxide?",
    ],
    "nasa_artemis_2_the_first_astronauts": [
        "Who is identified on screen as the Artemis II flight director?",
        "How many astronauts fly on Artemis II, and from which countries?",
        "How close to the moon will the spacecraft fly?",
        "Which two other countries plan crewed moon missions, and by when?",
        "How much does one Artemis launch cost?",
    ],
    "artificial_intelligence___introduction": [
        "Into which two words does she break the term artificial intelligence?",
        "What is her full definition of artificial intelligence?",
        "Which everyday examples of artificial intelligence does she give?",
        "What do you create instead of a pre-programmed machine?",
        "What is the difference between machine learning and deep learning?",
    ],
    "school_math_class": [
        "Which curriculum standard code appears on the opening slide?",
        "What is the problem about Chen, and what is the answer?",
        "What is the problem about Sarah and the balloons?",
        "When counting on to subtract, which number do you start from?",
        "How do you subtract three-digit numbers with borrowing?",
    ],
    "solving_simultaneous_equations": [
        "What does the method of substitution involve?",
        "In the first example, what does x equal after rearranging?",
        "What is the complete solution to the first pair of equations?",
        "What is the solution to the second pair of equations?",
        "How do you solve simultaneous equations using matrices?",
    ],
    "secrets_of_success": [
        "What question appears on screen alongside the research figures?",
        "What are the eight things that lead to success?",
        "What did Rupert Murdoch tell him about work?",
        "What does he say the word crap stands for?",
        "How much money did the people he interviewed earn?",
    ],
    "why_we_struggle_learning_languages": [
        "What myth about language learning does he set out to correct?",
        "Why does he say comparing yourself to a French child is unfair?",
        "What three advantages does he grant children?",
        "What is a spaced repetition system, and what did he do differently?",
        "Which spaced repetition app does he recommend by name?",
    ],
    "types_of_computers": [
        "Which four pieces of hardware are listed for a desktop computer?",
        "What does the tablet slide list under hardware and operating system?",
        "Why do businesses and schools often prefer desktops to laptops?",
        "How does he explain what a server does?",
        "Which brand of laptop does he recommend?",
    ],
    "what_to_do_if_your_computer_gets_a_virus": [
        "What three antivirus products are listed as examples on the slide?",
        "Which antivirus comes with Windows 10 by default?",
        "What are the three types of system scan?",
        "What is the last resort if the virus cannot be removed?",
        "What is the difference between a virus and a worm?",
    ],
    "human_computer_interaction_examples": [
        "What six items are on the agenda?",
        "When did the field arise, and what question drove it?",
        "Which five examples of HCI are discussed?",
        "Which components of HCI are listed?",
        "How long does the Cambridge HCI course take to complete?",
    ],
}

def main() -> bool:
    """Write the curated questions into every demo_metadata.json.

    Returns False when there is nothing to write to. Exposed as a function
    so prepare_demo.py can call it directly after re-processing, because
    re-processing rewrites demo_metadata.json and would otherwise drop
    these back to the generic per-category defaults.
    """
    # Folders beginning with an underscore are not part of the corpus.
    # demo_data/_backups/ holds copies kept for before-and-after comparison
    # and must stay exactly as it was recorded.
    metas = sorted(
        path for path in glob.glob("demo_data/**/demo_metadata.json",
                                   recursive=True)
        if not any(part.startswith("_")
                   for part in os.path.normpath(path).split(os.sep))
    )
    if not metas:
        print("No demo_metadata.json found. Run this from the project root.")
        return False

    used, updated, skipped = set(), 0, []

    for path in metas:
        folder = os.path.basename(os.path.dirname(path))
        match = next((k for k in SUGGESTIONS if k in folder.lower()), None)
        if match is None:
            skipped.append(folder)
            continue

        with open(path, encoding="utf-8") as fh:
            meta = json.load(fh)
        meta["sample_questions"] = SUGGESTIONS[match]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)

        used.add(match)
        updated += 1
        print(f"set 5 questions  {folder[:58]}")

    print(f"\nupdated {updated} of {len(metas)} videos")
    if skipped:
        print("no mapping for:", skipped)
    unused = set(SUGGESTIONS) - used
    if unused:
        print("mapping keys that matched nothing:", sorted(unused))
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
