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
    "how_ai_became_more_expensive": [
        "Which AI company is raising alarms about AI's impact on employment?",
        "Which tech companies does the video name as cutting jobs?",
        "In which year was ChatGPT released to the market?",
        "What does the video say made companies adopt AI so quickly?",
        "How many jobs has AI created in Germany?",
    ],
    "how_budget_ai_is_giving_china": [
        "How does President Trump describe the fears about AI?",
        "What happened in June to global usage of Chinese AI models?",
        "Which country had the early advantage in AI?",
        "Why does the video say Washington and Beijing are aligned?",
        "How much does China spend on AI research each year?",
    ],
    "the_surprising_solutions_to_the_world": [
        "Where does the programme open, and what was that land like 60 years ago?",
        "By what year will half the world's population face water scarcity?",
        "Who presents the programme, and what is her profession?",
        "Which organisation does Joel Ombok work for?",
        "How much does a desalination plant cost to build?",
    ],
    "how_to_make_goulash": [
        "How much beef chuck does the recipe use?",
        "How much red wine and beef broth go into the pot?",
        "How long does it simmer, and what happens just before that?",
        "Which two ingredients make the Spaetzle dough, and in what amounts?",
        "How many people does this recipe serve?",
    ],
    "how_to_make_the__original_orange_chicken": [
        "How much chicken thigh does the recipe use?",
        "How long does the battered chicken chill?",
        "What size does Jimmy Wang cut the thigh meat into, and why?",
        "How much orange juice and brown sugar go into the sauce?",
        "How many calories are in one serving of orange chicken?",
    ],
    "how_to_replace_the_battery_in_your_iphone_13": [
        "How many charge cycles is an iPhone battery rated for?",
        "Which screwdrivers does this repair need?",
        "What model number is printed on the battery?",
        "Roughly how long does a battery last for most users?",
        "How much does Apple charge for an official battery replacement?",
    ],
    "how_to_test_drive_and_buy_a_used_car": [
        "What rule about test drives is shown on screen as car buying etiquette?",
        "What three things does he check the car's title for?",
        "What year and model is the car on the title?",
        "What is the owner's first name?",
        "What price did the owner originally pay for the car?",
    ],
    "how_to_use_excel_for_beginners": [
        "What is each individual box in a worksheet called?",
        "How are the columns and the rows labelled?",
        "What do you get when you combine a column letter with a row number?",
        "Which two cells does Kevin use as examples of a cell address?",
        "How much does a Microsoft 365 subscription cost?",
    ],
    "make_churros_like_a_pro": [
        "How much water does the recipe use, in millilitres?",
        "How much butter, in ounces and in grams?",
        "How much flour goes into the dough?",
        "How many eggs does the recipe use?",
        "How many churros does this recipe make?",
    ],
    "different_types_of_network_servers": [
        "What does a DNS server do?",
        "What does DHCP stand for, and what does it configure automatically?",
        "What is a file share used for?",
        "Whose copyright notice appears on the slides?",
        "How much does a rack of data centre equipment cost?",
    ],
    "network_topologies_&_architectures": [
        "Which certification exam does this video prepare for?",
        "Which topology connects every device to one central point?",
        "What is a point-to-point topology?",
        "Which two network architectures are compared on the slides?",
        "How much does the CompTIA Network+ exam cost?",
    ],
    "operating_systems_overview": [
        "Why do you need an operating system?",
        "Which hardware components does the OS control the interaction between?",
        "Which three file management operations are listed?",
        "Which standard OS features appear on the slide?",
        "Which operating system has the largest market share?",
    ],
    "the_periodic_table": [
        "Who is named as the creator of the periodic table, and what are his dates?",
        "In which period were chemists trying to arrange the elements in a table?",
        "Which three periodic trends does the video cover?",
        "What does the arrangement of the elements reveal, according to the video?",
        "How many elements have been discovered since the year 2000?",
    ],
    "best_coffee_machine_for_home": [
        "Which machine is the number one pick at entry level?",
        "Which heating system does the Breville Bambino use?",
        "What does the video say the Bambino does not have?",
        "Which four steps make up the semi-automatic workflow?",
        "Which machine comes with the longest warranty?",
    ],
    "best_cordless_vacuum": [
        "Which vacuum is recommended at the entry level?",
        "What suction power is claimed for it, in kPa?",
        "How much runtime does it claim?",
        "How much does the entry level vacuum weigh?",
        "How much do replacement filters cost?",
    ],
    "if_you're_buying_a_laptop": [
        "Who presents the video, and what is his job title?",
        "Which processor family is shown on the Lenovo laptop?",
        "What improvement do the Arc Flow Fans claim?",
        "Which brands are credited for the clips shown?",
        "Which of these laptops has the longest warranty?",
    ],
    "iphone_18_pro_and_comparison": [
        "Which storage size and colour is the 18 Pro he received?",
        "What else is in the box besides the phone?",
        "Which phones are compared in the battery test?",
        "Which phone holds the highest battery percentage by the end?",
        "How much does the iPhone 18 Pro cost in Germany?",
    ],
    "new_2026_audi_q4_car_review": [
        "When was the Audi Q4 e-tron first launched?",
        "Which three rival cars does the presenter name?",
        "What does the presenter say about the front grille?",
        "Who presents the review?",
        "What does the Q4 e-tron cost in Germany?",
    ],
    "the_best_mattresses_of_2026": [
        "How many mattresses did he test last year?",
        "Who presents the video, and what is his role?",
        "What do the numbers on the thermal readout show?",
        "Which mattress brands appear on screen?",
        "How long is the warranty on the winning mattress?",
    ],
    "the_best_tvs_under_$1000": [
        "Who presents the video, and which site is he from?",
        "What does the on-screen disclaimer say about sponsorship?",
        "What price bracket does the video cover?",
        "Which TV brand and screen size appears in the listing?",
        "Which of these TVs has the best built-in sound?",
    ],
    "7_pieces_of_advice": [
        "At what age does Jack Ma say he began to know what he wanted to do?",
        "Which jobs did he apply for and get rejected from?",
        "What does he say to do instead of trying to be the best?",
        "Which publication produced this interview?",
        "How much is Jack Ma worth?",
    ],
    "microsoft_ceo_satya_nadella": [
        "Is Satya Nadella a morning person or a night owl?",
        "What is the number one icon on his phone's home screen?",
        "What does he say about Comic Sans?",
        "What is his favourite personal possession?",
        "What time does he go to bed?",
    ],
    "why_social_health_is_key": [
        "What is the 5-3-1 Guideline?",
        "Where and when was this talk recorded?",
        "Which three things did Maya do to manage her stress?",
        "What proportion of people does the talk say feel lonely?",
        "How many people were in the audience?",
    ],
    "18_things_i_wish_i_knew_before_visiting_berlin": [
        "Which tip percentages does the card terminal offer?",
        "What is point 18 about?",
        "What does point 17 say you still need?",
        "How did tipping in Berlin work before, according to the presenter?",
        "How much does a day ticket for Berlin public transport cost?",
    ],
    "a_day_in_the_life_of_a_harvard": [
        "What time does his first class begin?",
        "Which homework has he not done yet?",
        "Which subject's homework is shown on screen?",
        "How much time does he have before his first class?",
        "What is his grade point average?",
    ],
    "bremen_travel_guide": [
        "How far is Bremen Airport from the city?",
        "Who is the guide?",
        "Which three ways of travelling to the city does he name?",
        "What does he say about the size of the airport?",
        "How much does a hotel room in Bremen cost per night?",
    ],
    "cost_of_living_in_germany": [
        "Which three reasons for moving to Germany does she name?",
        "What does the opening title card say?",
        "Which expense does she cover first?",
        "Which composer is on the record sleeve shown?",
        "What is the average salary in Germany?",
    ],
    "german_supermarkets_explained": [
        "How often does the average American go to the grocery store?",
        "How often do Germans go, on average?",
        "Which city do the presenters live in?",
        "Why do people in urban areas shop almost daily?",
        "Which German supermarket chain has the lowest prices?",
    ],
    "how_to_learn_german_fast": [
        "How long did she take to go from zero to C1?",
        "Which certificate is shown on screen?",
        "Did she learn with a teacher or on her own?",
        "Which exam did she pass?",
        "How much does the Goethe C1 exam cost?",
    ],
    "japanese_minimalist": [
        "What time does she have breakfast?",
        "What is her job, and where does she live?",
        "Which two things does she say she will show how to make?",
        "What do the two halves of the 50 per cent caption refer to?",
        "How much does she spend on food each week?",
    ],
    "easy_english_conversation": [
        "What does 'ran into' mean, according to the board?",
        "Which phrases are given as alternatives to 'hang out'?",
        "Are these expressions formal or informal?",
        "What does Emma say is one of the best ways to learn expressions?",
        "Which of these expressions is the most common in writing?",
    ],
    "english_grammar_the_prepositions": [
        "Which four prepositions does the lesson cover?",
        "Which three columns are drawn on the board?",
        "Which preposition goes with car, taxi and boat?",
        "How accurate does James say these basic rules are?",
        "How many prepositions are there in English altogether?",
    ],
    "physics___what_is_a_vector": [
        "What definition of a vector is written on the board?",
        "Which two properties does a vector have?",
        "How is a force represented in a diagram?",
        "Which series is this lesson part of?",
        "What is the difference between a vector and a tensor?",
    ],
    "transcription_and_translation": [
        "What are the three stages of transcription?",
        "Which organelle is the site of protein manufacture?",
        "What is the sequence of the TATA box?",
        "What protects the messenger RNA at each end?",
        "How long does transcription take in a human cell?",
    ],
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
