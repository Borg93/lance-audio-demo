declare module 'snowball-stemmers' {
	/** A Snowball stemmer for one language, e.g. `newStemmer('swedish')`. */
	export function newStemmer(language: string): { stem(word: string): string };
	const snowball: { newStemmer: typeof newStemmer };
	export default snowball;
}
