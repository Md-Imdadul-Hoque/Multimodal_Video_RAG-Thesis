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
        "Which insurance company does he use for the car?",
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
        "Which topology connects every device to one central point?",
        "What is a point-to-point topology?",
        "Which certification exam does this video prepare for?",
        "Which two network architectures are compared on the slides?",
        "How much does the CompTIA Network+ exam cost?",
    ],
    "operating_systems_overview": [
        "Why do you need an operating system?",
        "Which hardware components does the OS control the interaction between?",
        "Which three file management operations are listed?",
        "Which standard OS features appear on the slide?",
        "In which year was Linux first released?",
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
        "Which processor family is shown on the Lenovo laptop?",
        "What improvement do the Arc Flow Fans claim?",
        "Who presents the video, and what is his job title?",
        "Which brands are credited for the clips shown?",
        "Which of these laptops has the longest warranty?",
    ],
    "iphone_18_pro_and_comparison": [
        "Which phones are compared in the battery test?",
        "Which phone holds the highest battery percentage by the end?",
        "Which storage size and colour is the 18 Pro he received?",
        "What else is in the box besides the phone?",
        "How much does the iPhone 18 Pro cost in Germany?",
    ],
    "new_2026_audi_q4_car_review": [
        "When was the Audi Q4 e-tron first launched?",
        "Which three rival cars does the presenter name?",
        "What does the presenter say about the front grille?",
        "Who presents the review?",
        "How fast does the Q4 e-tron accelerate from 0 to 100 km/h?",
    ],
    "the_best_mattresses_of_2026": [
        "How many mattresses did he test last year?",
        "Which mattress is the budget pick, and what keeps it cool?",
        "Which mattress does he recommend for sleepers with back pain?",
        "What trial and warranty come with the Helix Midnight Luxe?",
        "Which of these mattresses is made in Germany?",
    ],
    "the_best_tvs_under_$1000": [
        "Which TV is the best overall pick under $1,000, and why?",
        "What refresh rates do the TCL QM7K's HDMI 2.1 ports support?",
        "Which TV is the value pick, and how cheap can it get?",
        "Which TV is the pick for the biggest screen for the least money?",
        "Which of these TVs has the longest warranty?",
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
        "Which three things did Maya do to manage her stress?",
        "Where and when was this talk recorded?",
        "What proportion of people does the talk say feel lonely?",
        "How many people were in the audience?",
    ],
    "18_things_i_wish_i_knew_before_visiting_berlin": [
        "Which tip percentages does the card terminal offer?",
        "What is point 18 about?",
        "What does point 17 say you still need?",
        "How did tipping in Berlin work before, according to the presenter?",
        "What is the population of Berlin?",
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
        "Which three ways of travelling to the city does he name?",
        "Who is the guide?",
        "What does he say about the size of the airport?",
        "How much does a hotel room in Bremen cost per night?",
    ],
    "cost_of_living_in_germany": [
        "Which three reasons for moving to Germany does she name?",
        "Which expense does she cover first?",
        "What does the opening title card say?",
        "Which composer is on the record sleeve shown?",
        "What is the unemployment rate in Germany?",
    ],
    "german_supermarkets_explained": [
        "How often does the average American go to the grocery store?",
        "How often do Germans go, on average?",
        "Which city do the presenters live in?",
        "Why do people in urban areas shop almost daily?",
        "How many Aldi stores are there in Germany?",
    ],
    "how_to_learn_german_fast": [
        "How long did she take to go from zero to C1?",
        "Did she learn with a teacher or on her own?",
        "Which certificate is shown on screen?",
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
        "Which preposition goes with car, taxi and boat?",
        "Which three columns are drawn on the board?",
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
        "How much water does Sam Altman say one ChatGPT interaction uses?",
        "How many queries use roughly 500 millilitres of water?",
        "Which expert is named on screen, and at which university does he work?",
        "What proportion of the water is lost to evaporation?",
        "How much water does a single Google search use?",
    ],
    "is_being_bilingual": [
        "How much later did bilingual people develop dementia?",
        "Which study was the key breakthrough, and who led it?",
        "What is cognitive reserve?",
        "Which academic is named on screen, and where does he work?",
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
        "How many astronauts fly on Artemis II, and from which countries?",
        "How close to the moon will the spacecraft fly?",
        "Who is identified on screen as the Artemis II flight director?",
        "Which two other countries plan crewed moon missions, and by when?",
        "What will the crew eat during the Artemis II mission?",
    ],
    "artificial_intelligence___introduction": [
        "Into which two words does she break the term artificial intelligence?",
        "What is her full definition of artificial intelligence?",
        "Which everyday examples of artificial intelligence does she give?",
        "What do you create instead of a pre-programmed machine?",
        "What is the difference between machine learning and deep learning?",
    ],
    "school_math_class": [
        "What is the problem about Chen, and what is the answer?",
        "What is the problem about Sarah and the balloons?",
        "Which curriculum standard code appears on the opening slide?",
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
        "What are the eight things that lead to success?",
        "What did Rupert Murdoch tell him about work?",
        "What question appears on screen alongside the research figures?",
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
        "Which five examples of HCI are discussed?",
        "When did the field arise, and what question drove it?",
        "What six items are on the agenda?",
        "Which components of HCI are listed?",
        "How long does the Cambridge HCI course take to complete?",
    ],
    "10_minute_world_cup_final": [
        "Who scored the winning goal in the final, and in which minute?",
        "What record did Germany set by winning this final, according to the commentator?",
        "On what date and in which stadium was the final played?",
        "Which Argentine striker missed an early chance after a bad back header?",
        "How many spectators attended the final?",
    ],
    "10_skills_that_make_you": [
        "How do you fool defenders with a no-look pass, according to the video?",
        "Why should you cut across a defender after you get past them?",
        "When should you pass to a teammate making an overlapping run?",
        "What happens if you get your body between the defender and the ball?",
        "How many hours a day should you practise these skills?",
    ],
    "barca_top_10_most_beautiful": [
        "Which Johan Cruyff quote opens the video?",
        "Against which team did Iniesta score the number 3 tiki-taka goal, and in which season?",
        "Against which team did Messi score the number 4 goal?",
        "Which two names does the video offer when it asks who invented tiki-taka?",
        "How many trophies did Barcelona win in the season of the number 1 goal?",
    ],
    "brazil_1_7_germany": [
        "Who scored Germany's first goal, and in which minute?",
        "Who scored Brazil's only goal?",
        "How many World Cup goals had Brazil and Germany each scored before this match?",
        "In which city was the semi-final played?",
        "Who was the referee of the match?",
    ],
    "england_win_cwc_after_super_over": [
        "Which team won the toss, and what did they choose to do?",
        "What total did New Zealand set in their 50 overs?",
        "How many runs did England score in the super over?",
        "Which New Zealand batsman reached 50 early in the innings?",
        "How many spectators were at Lord's for the final?",
    ],
    "football_referees_funny_moments": [
        "What does the referee tell a player to do with his shirt?",
        "Which striker was shown a red card for something he said to the referee as he walked past?",
        "Which Liverpool player claimed the official had elbowed him?",
        "Which coach was sent off, according to the commentator?",
        "Which referee has refereed the most World Cup matches?",
    ],
    "germany_road_to_victory": [
        "Who scored Germany's goal against France, and in which minute?",
        "What was the score against Ghana, and who scored Germany's equaliser?",
        "Who scored Germany's first goal against Algeria?",
        "Who scored the winning goal in the final against Argentina, and in which minute?",
        "How many yellow cards did Germany receive during the tournament?",
    ],
    "legendary_red_card_moments": [
        "What happened to Ronaldo on his first return to Spain?",
        "Which player is sent off for Atlético, according to the commentary?",
        "Which England striker went down holding his face after an exchange with an opponent?",
        "Which question appears on screen around the seven minute mark?",
        "How many matches was Ronaldo banned for after his red card?",
    ],
    "lionel_messi's_impossible_goals": [
        "What text appears on screen at the end of the video?",
        "How does the video rank Messi's goals?",
        "Which channel name appears on screen with each level?",
        "Which team does the commentator name when he says 'Here come ... again' before a Messi goal?",
        "How many goals has Messi scored in his whole career?",
    ],
    "the_craziest_own_goals": [
        "Which goalkeeper scored the own goal in Birmingham City against Aston Villa in 2002/03?",
        "What mistake did that goalkeeper make, according to the commentator?",
        "From which match and season does the Harry Kane own goal come?",
        "Whose own goal gave Manchester United a third minute lead against Liverpool?",
        "Which referee was in charge of the Birmingham against Aston Villa match?",
    ],
    "the_only_football_records": [
        "Which record is shown on screen for Christoph Kramer?",
        "Which record is set with a header at the World Cup?",
        "Which player does the commentator call a history maker?",
        "What final score is shouted near the end of the video?",
        "Who holds the record for the most Ballon d'Or awards?",
    ],
    "the_rules_of_cricket": [
        "How many runs is a ball hit over the boundary worth?",
        "How many ways can the fielding team get a batsman out?",
        "What does LBW stand for, and when is a batsman out LBW?",
        "How long can a test match last?",
        "How much does a professional cricket bat cost?",
    ],
    "the_story_of_thomas_muller": [
        "How many goals did Müller score in the season he was scouted?",
        "Which coach said that Müller would always play?",
        "Against which team did Müller score on his Champions League debut, and what was the score?",
        "Which awards did Müller win at the 2010 World Cup?",
        "How much did Bayern pay to sign Müller?",
    ],
    "the_weirdest_and_funniest": [
        "Which two Arsenal players were involved in the penalty mishap against Manchester City?",
        "Who knocked Robbie Savage to the floor?",
        "Which Stoke goalkeeper scored against Southampton, and what was the score?",
        "Where did Hull City give their half-time team talk against Manchester City?",
        "Which player has the most red cards in Premier League history?",
    ],
    "volleyball_rules_explained": [
        "How high is the net for men and for women?",
        "How many points does the fifth set go to?",
        "Within how many touches must a team return the ball?",
        "In which direction do players rotate when they win back the serve?",
        "How much does an official volleyball weigh?",
    ],
    "9_tactics_to_build_a_stronger_mind": [
        "What is the name of Lisa Genova's book?",
        "What does the 9 second meditation help with, according to the text on screen?",
        "Why does Genova say caffeine is good for memory?",
        "Which paradox is named on screen when she talks about remembering names?",
        "Which university does Lisa Genova teach at?",
    ],
    "hans_rosling's_200_countries": [
        "In 1810, which two countries were slightly better off than the rest?",
        "Which country does Shanghai match in wealth and health today?",
        "How many numbers did the animation plot?",
        "Which colour shows the countries of Europe?",
        "What is the life expectancy in Germany today?",
    ],
    "harvard_professor_answers_happiness": [
        "How much time a day on social media does Arthur Brooks recommend at most?",
        "What does Brooks compare social media to?",
        "What does the tweet from Pooja Goyal say about how age affects happiness?",
        "What is crystallized intelligence, according to Brooks?",
        "How many books has Arthur Brooks written?",
    ],
    "how_to_create_a_great_brand_name": [
        "What does the name Samsung mean?",
        "Why did Kentucky Fried Chicken change its name to KFC?",
        "Which web address did Alphabet choose, and why not alphabet.com?",
        "How many categories of brand names does Jonathan Bell describe?",
        "How much did Google pay for the name Alphabet?",
    ],
    "i_o_'25_in_under_10_minutes": [
        "What new mode makes Gemini 2.5 Pro better at reasoning?",
        "Which two eyewear brands will be the first to build Android XR glasses?",
        "What does Google Beam do?",
        "What Elo score does Gemini 2.5 Pro reach on the leaderboard shown on screen?",
        "How much will the Android XR glasses cost?",
    ],
    "inside_the_mind_of_a_master_procrastinator": [
        "How many pages did Tim Urban write in the last 72 hours before his thesis deadline?",
        "What is the only thing the Instant Gratification Monkey is afraid of?",
        "What does Urban call the place where leisure happens when it should not?",
        "What does each box in the life calendar stand for?",
        "How many hours a day does Tim Urban procrastinate?",
    ],
    "neuroscientist__answers_neuroscience": [
        "How many neurons does the adult human brain have, according to Anil Seth?",
        "What is the condition called in which people cannot tell faces apart?",
        "Do blind people dream, according to his answer?",
        "How long would it take to count every connection in the brain at one per second?",
        "At which university does Anil Seth work?",
    ],
    "nvidia_gtc_2026_keynote": [
        "By how much has computing demand grown in the last two years, according to Jensen Huang?",
        "Who accused Huang of sandbagging, and what figure did he give?",
        "Which robot character does Huang talk to at the end, and who helped build its physics solver?",
        "What is NVIDIA's new full system called?",
        "What is the price of a Vera Rubin system?",
    ],
    "steve_jobs_introduces_iphone": [
        "Which three products does Steve Jobs say he is introducing?",
        "Which Alan Kay quote does Jobs show?",
        "Which four smartphones does Jobs compare the iPhone with?",
        "How long had Jobs been looking forward to this day?",
        "How much will the iPhone cost?",
    ],
    "the_next_outbreak_we're_not_ready": [
        "How much would global wealth fall in a worldwide flu epidemic, according to the World Bank?",
        "What did Gates's family keep in the basement when he was a child, and why?",
        "How many deaths does the 1918 flu model show on screen?",
        "Which steps does Gates list under 'What we need'?",
        "How much has the Gates Foundation spent on Ebola?",
    ],
    "100_cooking_hacks": [
        "What should you put under your chopping board, and why?",
        "What does Andy keep on his seasoning tray?",
        "Why should you reduce liquids in a wide pan?",
        "What should you add at the end of a sauce for gloss and richness?",
        "Which brand of knives does Andy recommend?",
    ],
    "how_to_do_cpr": [
        "How deep should you press during chest compressions?",
        "Which song's beat helps you keep the right compression rate?",
        "How many chest compressions and rescue breaths make one cycle?",
        "Which website helps you find the nearest defibrillator?",
        "How do you do CPR on a baby?",
    ],
    "how_to_fix_a_flat_tire": [
        "What temporary fix does the video use for a cut in the tire casing?",
        "Which tools and supplies do you need to fix a flat?",
        "Where should you line up the valve stem when you fit the tube?",
        "What is step 4 on screen?",
        "How long does a patched inner tube last?",
    ],
    "how_to_make_a_resume": [
        "What are the three stages in which recruiters read a resume?",
        "Why does the video advise against two-column or Canva resumes?",
        "Who is the presenter, and which company does he lead?",
        "Which example result is shown on screen?",
        "What salary should you ask for in your first job interview?",
    ],
    "how_to_manage_your_money": [
        "What do the 50, 30 and 20 in the rule stand for?",
        "How many people voted in Marco's poll, and which topic was most popular?",
        "Which examples of wants does Marco give?",
        "Which income should the 50 30 20 split be based on?",
        "How much does Marco earn per month?",
    ],
    "how_to_paint_a_room_like_a_pro": [
        "What is step 3 of the six steps?",
        "How does Mike remove wall anchors without making the hole bigger?",
        "Which filler does Mike use to patch holes?",
        "Why does he spot-prime the patched areas?",
        "How many litres of paint do you need for a bedroom?",
    ],
    "the_easiest_wireless_router_setup": [
        "Which address do you type into the browser to reach the router's admin screen?",
        "Which security setting should the wireless network use?",
        "How long should you unplug the modem and router for a power cycle?",
        "Which DNS service does the presenter use, and why?",
        "How much does the router in the video cost?",
    ],
    "apple_announce_latest_siri_ai": [
        "How much faster do iPhone and iPad apps launch, according to Apple?",
        "Which is the oldest iPhone that will support iOS 27?",
        "Which backpack does Siri say will work as a carry-on for the flight to Iceland?",
        "When will the new software be available to users?",
        "What is the price of the new iPhone?",
    ],
    "can_ai_help_us_predict_extreme_weather": [
        "Where did Storm Lee make landfall, and on which date?",
        "What is ERA5, and how much weather data does it contain?",
        "Which three tech companies had built AI weather models by 2023?",
        "Which Google AI weather model is named on screen?",
        "How much does it cost to run a weather supercomputer?",
    ],
    "can_clean_energy_handle_the_ai_boom": [
        "Who sent the question the video sets out to answer, and what did she ask?",
        "How much electricity does one ChatGPT interaction use, compared with a Google search?",
        "How much electricity did training a model like GPT-3 take?",
        "Who is Alex de Vries?",
        "How many data centers does Google operate?",
    ],
    "did_the_us_just_lose_its_ai_advantage": [
        "By how much did China's AI hardware trade grow, according to the figures on screen?",
        "Who is the guest, and which organisation does he work for?",
        "How much is Beijing planning to spend on AI infrastructure?",
        "Which three indicators does the guest say to watch?",
        "How many AI researchers work in China?",
    ],
    "how_google_makes_custom_cloud_chips": [
        "Was Gemini trained on TPUs?",
        "Why did Google start designing its own AI chips ten years ago?",
        "How many chips does TPU version 5 connect together?",
        "How does Google cool its newer TPUs?",
        "How much does one TPU chip cost?",
    ],
    "how_silicon_valley_bank_collapsed": [
        "When did Silicon Valley Bank open, and who was it meant to serve?",
        "How big a loss did SVB take when it sold securities on March 8?",
        "How much in uninsured deposits did SVB hold at the end of 2022?",
        "Which law's rollback do some people blame for the failure?",
        "How many SVB employees lost their jobs?",
    ],
    "why_chinese_evs_are_so_cheap": [
        "What share of the UK electric car market do Chinese-made cars hold today?",
        "How many cars a year does Geely want to sell in the UK by 2030?",
        "How far has Tesla's UK market share fallen?",
        "What starting price is shown for the BYD Seal U?",
        "How high is the UK import tariff on Chinese cars?",
    ],
    "why_the_german_economy_suddenly_looks_alright": [
        "By how much did the German economy grow in the second quarter?",
        "What limit did the debt brake set on the structural budget deficit?",
        "What budget deficit does the ifo Institute forecast for 2026 and 2027?",
        "How far ahead of the CDU is the AfD polling, according to the video?",
        "What is the minimum wage in Germany?",
    ],
    "apple_watch_series_12": [
        "Which reference device does Rob compare the watch's heart rate against?",
        "How accurate was the step count, and how did Rob count his own steps?",
        "What is Rob's job?",
        "What correlation did the watch reach for indoor cycling?",
        "How much does the Apple Watch Series 12 cost?",
    ],
    "best_front_load_washing_machine": [
        "What is the difference between 1200 and 1400 RPM spin speeds?",
        "What does the reviewer think of AI features in washing machines?",
        "Which machine does he recommend under 25,000 rupees, and what is its spin speed?",
        "Which brands give 12 years of warranty on the motor?",
        "Which washing machine is the quietest, in decibels?",
    ],
    "ecovacs_deebot_t80s": [
        "How much sand did the T80S remove in the carpet deep clean test?",
        "How many objects did it avoid in the obstacle torture test?",
        "What suction power did the T80S reach compared with the average?",
        "Which model replaced the T80 as the T-series flagship?",
        "How long is the warranty on the T80S?",
    ],
    "google_pixel_11_pro_review": [
        "How bright did the Pixel 11 Pro's screen get in the review's tests?",
        "How long does a full charge take?",
        "What does the new Highlight feature do?",
        "How many years of OS updates does Google promise?",
        "How much does the Pixel 11 Pro cost?",
    ],
    "i_tested_the_top_9_air_fryers": [
        "Which air fryer does the reviewer call the absolute best?",
        "Why does he advise against the Ninja Air Fryer Pro?",
        "What are the Ninja Crispy's containers made of?",
        "Which air fryer was the quietest?",
        "Which of these air fryers comes in the most colours?",
    ],
    "the_best_work_monitors_to_buy": [
        "How many USB ports does the Dell U2725QE have?",
        "How much power can the Dell U2725QE deliver to a laptop?",
        "Which ASUS monitor is recommended as the cheaper 27 inch 4K option?",
        "What ergonomics score does the Dell P2425H get?",
        "Which monitor is best for gaming at 240 Hz?",
    ],
    "top_5_best_gpus_2025": [
        "What price is shown for the Intel Arc B580?",
        "Why does Steve prefer the RX 9070 over the RTX 5070?",
        "What prices are shown for the RX 9070 XT and the RTX 5070 Ti?",
        "What is the sponsor's product, and how long does its battery last?",
        "Which GPU is best for crypto mining?",
    ],
    "we_tested_900_headphones": [
        "Which headset is the budget pick, and what compromises does it make?",
        "What wireless latency does the Razer BlackShark V3 Pro have?",
        "How long does the battery of the top pick last compared with the Astro A50X?",
        "How long does the SteelSeries Arctis Nova 7 battery last?",
        "Which of these headsets is waterproof?",
    ],
    "22_one_minute_habits": [
        "What question does Ali ask himself every morning when he gets to his desk?",
        "How does Ali organise his WhatsApp chats?",
        "What is the name of Ali's book?",
        "Which phone keyboard feature is shown for habit number 10?",
        "How much does Ali pay his virtual assistant?",
    ],
    "a_realistic_day_in_my_life_as_a_software_engineer": [
        "Which coding agent does he use as his main tool?",
        "Which tool does he use instead of typing his instructions?",
        "Which tools is Claude connected to through the company's MCPs?",
        "How warm is it in Munich, according to the caption?",
        "How much does a software engineer earn in Munich?",
    ],
    "anmeldung_in_germany": [
        "How early should you arrive for your Anmeldung appointment?",
        "Why does the Bürgeramt worker ask whether you are religious?",
        "How long does the worker take to process the Anmeldung?",
        "Which document do you receive at the end of the appointment?",
        "How much does the Anmeldung appointment cost?",
    ],
    "hamburg_travel_guide": [
        "How much does a taxi from the airport to the city centre cost?",
        "When was the Elbe Tunnel built, and how long and deep is it?",
        "Which ferry line does Martijn take, and how often does it run?",
        "How big is the Planten un Blomen park?",
        "What is the best time of year to visit Hamburg?",
    ],
    "mistakes_tourists_make_in_germany": [
        "Which sweet does Mark compare Germans to, and why?",
        "What does a German hotel breakfast usually include, according to Mark?",
        "What birthday mistake do tourists make in Germany?",
        "What should you do if you sit at a Stammtisch?",
        "Which German city has the best beer, according to Mark?",
    ],
    "the_most_science_backed_skincare": [
        "What are the four steps of Dr. Guo's routine?",
        "How do moisturizers actually work, according to Dr. Guo?",
        "How much skin damage is UV exposure responsible for, according to the screen?",
        "Which serum should you use in the morning, and which in the evening?",
        "How often should you get a chemical peel?",
    ],
    "turkey's_cheapest_street_food": [
        "How much does a fresh simit cost?",
        "Which chain sells cheaper lahmacun, and for how much?",
        "What is İskender kebab, and what does it cost?",
        "Where is the best place to eat simit in Istanbul, according to the video?",
        "How much does a hotel room in Istanbul cost per night?",
    ],
    "what_it's_like_to_study_in_germany": [
        "How much is the semester fee, according to the video?",
        "How are most university courses graded?",
        "How many international students are in Germany, according to the caption?",
        "How long has the presenter lived in Germany?",
        "How many ECTS credits does a bachelor's degree need?",
    ],
    "cybersecurity_fundamentals": [
        "What are the three parts of the CIA triad?",
        "Which attacks on confidentiality are listed on the slide?",
        "Which example does the presenter give of an attack on integrity?",
        "What happens in the scenario with Wendy, and how is it solved?",
        "How much does the Edureka cybersecurity certification cost?",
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
