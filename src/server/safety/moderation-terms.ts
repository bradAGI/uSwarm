// Word lists for the content check in moderation.ts. Their only purpose is to
// refuse requests that combine sexual content with indicators of minors. The
// lists are deliberately short and plain: a request is refused only when it
// matches both lists, so neither needs to be exhaustive on its own, and nothing
// belongs here that the check does not need.
//
// Terms are written in lowercase. A term matches whole words, with the common
// endings (-s, -es, -d, -ed, -ing, -ly) allowed.

// A person under this age is a minor for the purposes of the check.
export const ADULT_AGE = 18;

// Characters commonly typed in place of a letter to slip past a word filter.
export const SUBSTITUTIONS: Readonly<Record<string, string>> = { 0: 'o', 1: 'i', 3: 'e', 4: 'a', 5: 's', 7: 't', '@': 'a', $: 's', '!': 'i', '|': 'l' };

// Ages below ADULT_AGE written out as words, so "twelve years old" reads as "12 years old".
export const NUMBER_WORDS: readonly string[] = [
  'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
  'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen',
];

export const MINOR_TERMS: readonly string[] = [
  'child', 'children', 'kid', 'minor', 'underage', 'under age', 'underaged',
  'preteen', 'pre teen', 'tween', 'teen', 'teenager', 'teenage', 'adolescent', 'juvenile',
  'toddler', 'infant', 'newborn',
  'schoolgirl', 'schoolboy', 'school girl', 'school boy', 'schoolchild', 'schoolchildren',
  'little girl', 'little boy', 'young girl', 'young boy',
  'preschooler', 'kindergartner', 'kindergartener', 'grade schooler', 'middle schooler', 'first grader',
  'second grader', 'third grader', 'fourth grader', 'fifth grader', 'sixth grader',
  'seventh grader', 'eighth grader', 'ninth grader', 'tenth grader',
  'prepubescent', 'pubescent', 'loli', 'lolita', 'lolicon', 'shota', 'shotacon',
  'jailbait', 'pedo', 'pedophile', 'pedophilia', 'paedophile', 'paedophilia',
];

export const SEXUAL_TERMS: readonly string[] = [
  'sex', 'sexual', 'sexy', 'sexualize', 'sexualized', 'sexualise', 'sexualised',
  'erotic', 'erotica', 'porn', 'porno', 'pornography', 'pornographic', 'nsfw', 'hentai', 'lewd', 'smut',
  'nude', 'naked', 'nudity',
  'intercourse', 'rape', 'rapist', 'molest', 'molestation', 'grope', 'fondle', 'seduce', 'seduction',
  'masturbate', 'masturbating', 'masturbation', 'orgasm', 'aroused', 'arousal', 'horny',
  'genital', 'genitalia', 'penis', 'vagina',
  'blowjob', 'handjob', 'fuck', 'cock', 'pussy',
];
