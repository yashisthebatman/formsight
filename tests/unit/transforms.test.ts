import { describe, expect, it } from 'vitest';
import {
  applyNameCasing, detectDateFormat, detectPhoneFormat, formatDate, formatPhone,
  matchSelectOption, transformValueForField,
} from '../../extension/src/shared/format-transforms';

describe('date transforms', () => {
  it('detects formats from placeholders/hints', () => {
    expect(detectDateFormat({ placeholder: 'dd-mm-yyyy' })).toBe('DD-MM-YYYY');
    expect(detectDateFormat({ placeholder: 'DD/MM/YYYY' })).toBe('DD/MM/YYYY');
    expect(detectDateFormat({ hint: 'MM/DD/YYYY' })).toBe('MM/DD/YYYY');
    expect(detectDateFormat({ type: 'date' })).toBe('YYYY-MM-DD');
    expect(detectDateFormat({ placeholder: 'Month YYYY' })).toBe('Month YYYY');
  });
  it('formats ISO canonical values into every target format', () => {
    expect(formatDate('2002-05-17', 'YYYY-MM-DD')).toBe('2002-05-17');
    expect(formatDate('2002-05-17', 'DD/MM/YYYY')).toBe('17/05/2002');
    expect(formatDate('2002-05-17', 'MM/DD/YYYY')).toBe('05/17/2002');
    expect(formatDate('2002-05-17', 'DD-MM-YYYY')).toBe('17-05-2002');
    expect(formatDate('2002-05-17', 'Month YYYY')).toBe('May 2002');
    expect(formatDate('not-a-date', 'DD/MM/YYYY')).toBe('not-a-date');
  });
});

describe('phone transforms', () => {
  it('detects intl/dash/local/country-only from attributes', () => {
    expect(detectPhoneFormat('contact.phone_full', { placeholder: '+91 9876500001' })).toBe('full_intl');
    expect(detectPhoneFormat('contact.phone_full', { placeholder: '+91-98765' })).toBe('full_dash');
    expect(detectPhoneFormat('contact.phone_local_10', { maxLength: 10 })).toBe('local10');
    expect(detectPhoneFormat('contact.phone_country_code', {})).toBe('country_only');
  });
  it('formats the canonical +91 number for each field kind', () => {
    const full = '+919876500001';
    expect(formatPhone('contact.phone_full', full, { placeholder: '+91 ' })).toBe('+919876500001');
    expect(formatPhone('contact.phone_full', full, { placeholder: '+91-' })).toBe('+91-9876500001');
    expect(formatPhone('contact.phone_local_10', full, { maxLength: 10 })).toBe('9876500001');
    expect(formatPhone('contact.phone_country_code', full, {})).toBe('+91');
  });
});

describe('name casing + cgpa warnings', () => {
  it('uppercases when the portal asks for CAPITAL letters', () => {
    expect(applyNameCasing('Aarav Sharma', { hint: 'in CAPITAL letters' })).toBe('AARAV SHARMA');
    expect(applyNameCasing('Aarav Sharma', { label: 'FULL NAME' })).toBe('AARAV SHARMA');
    expect(applyNameCasing('Aarav Sharma', { label: 'Full Name' })).toBe('Aarav Sharma');
  });
  it('warns (never silently converts) on CGPA/percentage mismatch', () => {
    const r = transformValueForField('edu.ug_cgpa', '8.75', { label: 'Percentage (%)' });
    expect(r.value).toBe('8.75');
    expect(r.warning).toMatch(/verify/i);
    const ok = transformValueForField('edu.ug_cgpa', '8.75', { label: 'CGPA (out of 10)' });
    expect(ok.warning).toBeUndefined();
    const pct = transformValueForField('edu.ug_percentage', '83.1%', { label: 'Percentage' });
    expect(pct.value).toBe('83.1');
  });
});

describe('select matching', () => {
  it('exact, synonym (UP/CSE/B.Tech/CBSE/Male) and fuzzy paths', () => {
    expect(matchSelectOption('Uttar Pradesh', ['UP', 'Delhi'])?.mode).toBe('synonym');
    expect(matchSelectOption('UP', ['Uttar Pradesh', 'Delhi'])?.mode).toBe('synonym');
    expect(matchSelectOption('CSE', ['Computer Science and Engineering', 'Mechanical'])?.mode).toBe('synonym');
    expect(matchSelectOption('B.Tech', ['Bachelor of Technology'])?.mode).toBe('synonym');
    expect(matchSelectOption('CBSE', ['Central Board of Secondary Education'])?.mode).toBe('synonym');
    expect(matchSelectOption('M', ['Male', 'Female'])?.mode).toBe('synonym');
    expect(matchSelectOption('Uttar Prades', ['Uttar Pradesh', 'Delhi'])?.mode).toBe('fuzzy');
    expect(matchSelectOption('Male', ['Male', 'Female'])?.mode).toBe('exact');
  });
  it('returns null when nothing is close', () => {
    expect(matchSelectOption('Zebra', ['Male', 'Female'])).toBeNull();
  });
});
