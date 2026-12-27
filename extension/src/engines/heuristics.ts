/**
 * Chrome-style heuristic baseline engine.
 *
 * Mirrors `heuristic_predict` in ml/generate_dataset.py (same rule order and
 * confidences) so the popup "compare" mode and the Python benchmark measure
 * the same baseline. Runs locally on sanitised context only.
 */
import type { FieldContextInput } from '../shared/context-formatter';
import type { InferenceEngine, Prediction, FieldTriple } from './types';

type Rule = [string[], string, number];

const RULES: Rule[] = [
  [['password', 'cvv', 'otp', 'captcha', 'card number', 'credit card', 'promo', 'coupon',
    'referral code', 'security question', 'search', 'feedback', 'quantity', 'maiden'],
   'UNKNOWN_DO_NOT_FILL', 0.92],
  [['father'], 'person.father_name', 0.88],
  [["mother's name", 'mother name'], 'person.mother_name', 0.88],
  [['guardian'], 'person.guardian_name', 0.85],
  [['aadhaar', 'aadhar'], 'gov_id.aadhaar_masked_optin', 0.9],
  [['passport'], 'gov_id.passport_optin', 0.9],
  [['pan'], 'gov_id.pan_masked_optin', 0.9],
  [['alternate email', 'alt email', 'secondary email'], 'contact.alt_email', 0.9],
  [['alternate phone', 'alt phone', 'secondary phone', 'alt mobile'], 'contact.alt_phone', 0.9],
  [['country code', 'isd code'], 'contact.phone_country_code', 0.88],
  [['10-digit', '10 digit', 'without country code'], 'contact.phone_local_10', 0.85],
  [['e-mail', 'email', 'mail id'], 'contact.email', 0.9],
  [['permanent'], '__PERM__', 0],
  [['date of birth', 'dob', 'd.o.b', 'birth date'], 'person.dob', 0.9],
  [['gender', 'sex'], 'person.gender', 0.88],
  [['nationality'], 'person.nationality', 0.88],
  [['marital'], 'person.marital_status', 0.88],
  [['preferred name', 'name you go by'], 'person.preferred_name', 0.85],
  [['first name', 'given name'], 'person.first_name', 0.9],
  [['middle name'], 'person.middle_name', 0.9],
  [['last name', 'surname', 'family name'], 'person.last_name', 0.9],
  [['full name', 'applicant name', 'candidate name'], 'person.full_name', 0.9],
  [['backlog', 'arrear', 'kt'], 'edu.backlogs_count', 0.9],
  [['roll no', 'roll number', 'enrollment', 'enrolment'], 'edu.ug_roll_number', 0.88],
  [['class 12', '12th', 'xii'], '__C12__', 0],
  [['class 10', '10th', 'ssc'], '__C10__', 0],
  [['cgpa', 'gpa'], 'edu.ug_cgpa', 0.88],
  [['college', 'university', 'clg', 'institution'], 'edu.ug_college', 0.85],
  [['branch', 'specialization', 'specialisation'], 'edu.ug_branch', 0.85],
  [['graduation year', 'passout', 'grad year'], 'edu.ug_grad_year', 0.85],
  [['start year', 'admission year'], 'edu.ug_start_year', 0.8],
  [['percentage', '%age', '%'], 'edu.ug_percentage', 0.75],
  [['notice period'], 'work.notice_period_days', 0.9],
  [['expected ctc', 'expected pkg', 'expected salary'], 'work.expected_ctc', 0.9],
  [['current ctc', 'current salary'], 'work.current_ctc', 0.88],
  [['total experience', 'years of experience', 'total exp'], 'work.total_exp_years', 0.88],
  [['relocate', 'relocation'], 'work.willing_to_relocate', 0.9],
  [['authoriz', 'authoris', 'work permit'], 'work.work_authorization', 0.85],
  [['current company', 'current employer', 'present company', 'organisation', 'organization'], 'work.current_company', 0.85],
  [['designation', 'job title', 'current title'], 'work.current_title', 0.85],
  [['linkedin'], 'links.linkedin', 0.95],
  [['github'], 'links.github', 0.95],
  [['leetcode', 'hackerrank', 'codechef', 'coding profile'], 'links.leetcode_or_coding', 0.9],
  [['portfolio', 'personal website'], 'links.portfolio', 0.9],
  [['landmark'], 'addr_curr.landmark', 0.85],
  [['phone', 'mobile', 'mob no', 'telephone', 'whatsapp'], 'contact.phone_full', 0.85],
  [['pin code', 'pincode', 'postal', 'zip'], 'addr_curr.postal_code', 0.85],
  [['district', 'zilla'], 'addr_curr.district', 0.8],
  [['city', 'town'], 'addr_curr.city', 0.8],
  [['state', 'province'], 'addr_curr.state', 0.8],
  [['country'], 'addr_curr.country', 0.8],
  [['line 1', 'address line', 'street'], 'addr_curr.line1', 0.8],
  [['line 2', 'apartment'], 'addr_curr.line2', 0.75],
  [['address', 'ghar ka pata'], 'addr_curr.full', 0.8],
  [['degree', 'qualification'], 'edu.ug_degree', 0.8],
  [['name'], 'person.full_name', 0.55],
];

function resolveSecondStage(text: string, token: string): [string, number] {
  if (token === '__PERM__') {
    if (text.includes('pin') || text.includes('postal') || text.includes('pincode')) return ['addr_perm.postal_code', 0.88];
    if (text.includes('city')) return ['addr_perm.city', 0.88];
    if (text.includes('state')) return ['addr_perm.state', 0.88];
    if (text.includes('district')) return ['addr_perm.district', 0.85];
    if (text.includes('country')) return ['addr_perm.country', 0.85];
    if (text.includes('line 2')) return ['addr_perm.line2', 0.85];
    if (text.includes('line 1')) return ['addr_perm.line1', 0.85];
    return ['addr_perm.full', 0.85];
  }
  const base = token === '__C12__' ? 'edu.class12' : 'edu.class10';
  if (text.includes('board')) return [`${base}_board`, 0.9];
  if (text.includes('school')) return [`${base}_school`, 0.88];
  if (text.includes('percentage') || text.includes('%')) return [`${base}_percentage`, 0.88];
  if (text.includes('year')) return [`${base}_year`, 0.85];
  return ['UNKNOWN_DO_NOT_FILL', 0.4];
}

export function heuristicPredict(field: FieldContextInput): Prediction {
  const text = ['label', 'name', 'id', 'ac', 'placeholder', 'aria', 'hint']
    .map((k) => String(field[k as keyof FieldContextInput] ?? '')).join(' ').toLowerCase();
  const ac = String(field.ac ?? '').toLowerCase();
  const acMap: Record<string, string> = {
    email: 'contact.email', tel: 'contact.phone_full', name: 'person.full_name',
    'given-name': 'person.first_name', 'family-name': 'person.last_name', bday: 'person.dob',
  };
  if (ac in acMap) return { canonical_key: acMap[ac], confidence: ac === 'email' ? 0.97 : ac === 'name' || ac === 'given-name' || ac === 'family-name' || ac === 'bday' ? 0.95 : 0.9, engine: 'heuristic' };
  for (const [needles, key, conf] of RULES) {
    if (needles.some((n) => text.includes(n))) {
      if (key.startsWith('__')) {
        const [resolved, c] = resolveSecondStage(text, key);
        return { canonical_key: resolved, confidence: c, engine: 'heuristic' };
      }
      return { canonical_key: key, confidence: conf, engine: 'heuristic' };
    }
  }
  return { canonical_key: 'UNKNOWN_DO_NOT_FILL', confidence: 0.45, engine: 'heuristic' };
}

export class HeuristicBaselineEngine implements InferenceEngine {
  readonly name = 'heuristic';
  async predict(triples: FieldTriple[]): Promise<Prediction[]> {
    return triples.map((t) => heuristicPredict(t.cur));
  }
}
