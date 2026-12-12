import crypto from 'crypto';
import dotenv from 'dotenv';
import express from 'express';
import fs from 'fs';
import multer from 'multer';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { z } from 'zod';
import {
  analyzeAcademicPerformanceWithAI,
  chatAcademicAssistant,
  generateQuizFromDocument,
  summarizeStudyDocument,
} from './server/ai';
import {
  hashPassword,
  requireAuth,
  requireRole,
  signSessionToken,
  verifyPassword,
  type AuthenticatedRequest,
} from './server/auth';
import {
  addAuditLog,
  addNotification,
  buildStudentAIContext,
  computeGradeForPercentage,
  computeStudentAttendanceSummary,
  computeStudentSGPAAndCGPA,
  getDb,
  initDatabase,
  sanitizeUser,
  saveDatabase,
  UPLOADS_DIR,
} from './server/store';

dotenv.config();

initDatabase();

const app = express();
app.use(express.json({ limit: '4mb' }));

// Configure Multer with 10MB file limit and safe filename sanitization
const storage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    if (!fs.existsSync(UPLOADS_DIR)) {
      fs.mkdirSync(UPLOADS_DIR, { recursive: true });
    }
    cb(null, UPLOADS_DIR);
  },
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase().replace(/[^a-z0-9.]/g, '');
    const safeBase = path
      .basename(file.originalname, path.extname(file.originalname))
      .replace(/[^a-zA-Z0-9_-]/g, '_')
      .slice(0, 40);
    cb(null, `${Date.now()}_${crypto.randomBytes(4).toString('hex')}_${safeBase}${ext}`);
  },
});

const ALLOWED_EXTENSIONS = new Set([
  '.pdf',
  '.txt',
  '.md',
  '.doc',
  '.docx',
  '.ppt',
  '.pptx',
  '.png',
  '.jpg',
  '.jpeg',
  '.csv',
]);

const upload = multer({
  storage,
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      return cb(new Error('Unsupported file type. Allowed: PDF, TXT, MD, DOC/X, PPT/X, PNG, JPG, CSV.'));
    }
    cb(null, true);
  },
});

const uploadMemory = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    if (!new Set(['.pdf', '.txt', '.md', '.csv', '.png', '.jpg', '.jpeg']).has(ext)) {
      return cb(new Error('AI analyzer supports PDF, TXT, MD, CSV, PNG, or JPG files up to 10MB.'));
    }
    cb(null, true);
  },
});

const getUserById = (id: string) => getDb().users.find((u) => u.id === id);
const authGuard = requireAuth(getUserById);

// ============================================================================
// 1. AUTHENTICATION & SETUP ROUTES
// ============================================================================

app.get('/api/auth/status', (_req, res) => {
  const db = getDb();
  const adminExists = db.users.some((u) => u.role === 'admin' && u.active);
  res.json({
    adminClaimed: adminExists,
    firebaseConfigured: false,
    demoMode: true,
  });
});

app.post('/api/auth/claim-admin', (req, res) => {
  const schema = z.object({
    name: z.string().min(2).max(100),
    email: z.string().email(),
    password: z.string().min(8).max(128),
    passcode: z.string().optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid admin setup details. Password must be at least 8 characters.' });
  }

  const db = getDb();
  const alreadyClaimed = db.users.some((u) => u.role === 'admin');
  if (alreadyClaimed) {
    return res.status(409).json({ error: 'Administrator account has already been claimed. Please sign in.' });
  }

  const envPasscode = process.env.ADMIN_PASSCODE?.trim();
  if (envPasscode && parsed.data.passcode !== envPasscode) {
    return res.status(403).json({ error: 'Invalid administrator setup passcode.' });
  }

  const existingEmail = db.users.find((u) => u.email.toLowerCase() === parsed.data.email.toLowerCase());
  if (existingEmail) {
    return res.status(409).json({ error: 'Email already registered under another role.' });
  }

  const newAdmin = {
    id: `user-admin-${crypto.randomUUID().slice(0, 8)}`,
    email: parsed.data.email.toLowerCase(),
    name: parsed.data.name.trim(),
    role: 'admin' as const,
    active: true,
    createdAt: new Date().toISOString(),
    passwordHash: hashPassword(parsed.data.password),
  };

  db.users.push(newAdmin);
  saveDatabase();
  addAuditLog({
    actorId: newAdmin.id,
    actorName: newAdmin.name,
    actorRole: 'admin',
    action: 'CLAIM_ADMIN_ACCOUNT',
    targetType: 'user',
    targetId: newAdmin.id,
    details: 'Initial administrator account claimed and configured.',
  });

  const token = signSessionToken(newAdmin);
  res.status(201).json({ token, user: sanitizeUser(newAdmin) });
});

app.post('/api/auth/login', (req, res) => {
  const schema = z.object({
    email: z.string().email(),
    password: z.string().min(1),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Please provide a valid email and password.' });
  }

  const db = getDb();
  const user = db.users.find((u) => u.email.toLowerCase() === parsed.data.email.toLowerCase());
  if (!user || !verifyPassword(parsed.data.password, user.passwordHash)) {
    return res.status(401).json({ error: 'Invalid email or password.' });
  }
  if (!user.active) {
    return res.status(403).json({ error: 'Your account has been deactivated by an administrator.' });
  }

  const token = signSessionToken(user);
  res.json({ token, user: sanitizeUser(user) });
});

app.post('/api/auth/demo-login', (req, res) => {
  const schema = z.object({
    role: z.enum(['student', 'teacher']),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Demo login is only permitted for non-admin student or teacher roles.' });
  }

  const db = getDb();
  const targetEmail =
    parsed.data.role === 'student'
      ? 'aarav.sharma@studentfirst.edu'
      : 'meera.nair@studentfirst.edu';

  const user = db.users.find((u) => u.email === targetEmail && u.role === parsed.data.role);
  if (!user || !user.active) {
    return res.status(404).json({ error: 'Demo profile is unavailable.' });
  }

  const token = signSessionToken(user);
  res.json({ token, user: sanitizeUser(user) });
});

app.post('/api/auth/register', (req, res) => {
  const schema = z.object({
    name: z.string().min(2).max(100),
    email: z.string().email(),
    password: z.string().min(6).max(128),
    role: z.enum(['student', 'teacher']),
    departmentId: z.string().min(1),
    semester: z.number().int().min(1).max(8).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid registration fields.' });
  }

  const db = getDb();
  if (db.users.some((u) => u.email.toLowerCase() === parsed.data.email.toLowerCase())) {
    return res.status(409).json({ error: 'An account with this email already exists.' });
  }

  const dept = db.departments.find((d) => d.id === parsed.data.departmentId);
  if (!dept) {
    return res.status(400).json({ error: 'Selected department does not exist.' });
  }

  const userId = `user-${parsed.data.role}-${crypto.randomUUID().slice(0, 8)}`;
  const newUser = {
    id: userId,
    email: parsed.data.email.toLowerCase(),
    name: parsed.data.name.trim(),
    role: parsed.data.role,
    active: true,
    departmentId: dept.id,
    createdAt: new Date().toISOString(),
    passwordHash: hashPassword(parsed.data.password),
  };
  db.users.push(newUser);

  if (parsed.data.role === 'student') {
    const course = db.courses.find((c) => c.departmentId === dept.id) || db.courses[0];
    const num = db.students.length + 1;
    db.students.push({
      id: `student-${crypto.randomUUID().slice(0, 6)}`,
      userId,
      studentCode: `SF-2026-${dept.code}-${String(num).padStart(3, '0')}`,
      name: newUser.name,
      email: newUser.email,
      departmentId: dept.id,
      courseId: course.id,
      semester: parsed.data.semester || 5,
      rollNumber: `${dept.code}${500 + num}`,
      batch: '2026-2030',
      phone: '',
      guardianName: '',
      guardianPhone: '',
      address: '',
      bloodGroup: 'O+',
      dateOfBirth: '2006-01-01',
      active: true,
    });
  } else {
    const num = db.teachers.length + 1;
    db.teachers.push({
      id: `teacher-${crypto.randomUUID().slice(0, 6)}`,
      userId,
      employeeCode: `FAC-${dept.code}-${100 + num}`,
      name: newUser.name,
      email: newUser.email,
      departmentId: dept.id,
      designation: 'Assistant Professor',
      specialization: dept.name,
      phone: '',
      officeRoom: 'Faculty Block',
      active: true,
    });
  }

  saveDatabase();
  const token = signSessionToken(newUser);
  res.status(201).json({ token, user: sanitizeUser(newUser) });
});

app.get('/api/auth/me', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = db.users.find((u) => u.id === req.authUser!.userId)!;
  const studentProfile =
    user.role === 'student' ? db.students.find((s) => s.userId === user.id) : undefined;
  const teacherProfile =
    user.role === 'teacher' ? db.teachers.find((t) => t.userId === user.id) : undefined;

  res.json({
    user: sanitizeUser(user),
    studentProfile,
    teacherProfile,
  });
});

app.patch('/api/auth/profile', authGuard, (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    name: z.string().min(2).max(100).optional(),
    phone: z.string().max(30).optional(),
    address: z.string().max(300).optional(),
    guardianName: z.string().max(100).optional(),
    guardianPhone: z.string().max(30).optional(),
    specialization: z.string().max(150).optional(),
    officeRoom: z.string().max(80).optional(),
    newPassword: z.string().min(6).max(128).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid profile update fields.' });
  }

  const db = getDb();
  const user = db.users.find((u) => u.id === req.authUser!.userId)!;
  if (parsed.data.name) user.name = parsed.data.name.trim();
  if (parsed.data.phone !== undefined) user.phone = parsed.data.phone;
  if (parsed.data.newPassword) {
    user.passwordHash = hashPassword(parsed.data.newPassword);
  }

  if (user.role === 'student') {
    const sp = db.students.find((s) => s.userId === user.id);
    if (sp) {
      if (parsed.data.name) sp.name = parsed.data.name.trim();
      if (parsed.data.phone !== undefined) sp.phone = parsed.data.phone;
      if (parsed.data.address !== undefined) sp.address = parsed.data.address;
      if (parsed.data.guardianName !== undefined) sp.guardianName = parsed.data.guardianName;
      if (parsed.data.guardianPhone !== undefined) sp.guardianPhone = parsed.data.guardianPhone;
    }
  } else if (user.role === 'teacher') {
    const tp = db.teachers.find((t) => t.userId === user.id);
    if (tp) {
      if (parsed.data.name) tp.name = parsed.data.name.trim();
      if (parsed.data.phone !== undefined) tp.phone = parsed.data.phone;
      if (parsed.data.specialization !== undefined) tp.specialization = parsed.data.specialization;
      if (parsed.data.officeRoom !== undefined) tp.officeRoom = parsed.data.officeRoom;
    }
  }

  saveDatabase();
  res.json({ user: sanitizeUser(user) });
});

// ============================================================================
// 2. CORE METADATA & ADMIN STRUCTURE CRUD
// ============================================================================

app.get('/api/meta', (_req, res) => {
  const db = getDb();
  res.json({
    departments: db.departments,
    courses: db.courses,
    semesters: db.semesters,
    subjects: db.subjects,
    gradingRules: db.gradingRules,
    teachers: db.teachers.map((t) => ({
      id: t.id,
      userId: t.userId,
      employeeCode: t.employeeCode,
      name: t.name,
      email: t.email,
      departmentId: t.departmentId,
      designation: t.designation,
      specialization: t.specialization,
      officeRoom: t.officeRoom,
      avatarUrl: t.avatarUrl,
      active: t.active,
    })),
  });
});

app.post('/api/departments', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    code: z.string().min(2).max(15),
    name: z.string().min(2).max(120),
    hodName: z.string().min(2).max(100),
    description: z.string().max(400),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid department payload.' });

  const db = getDb();
  const dept = {
    id: `dept-${crypto.randomUUID().slice(0, 6)}`,
    ...parsed.data,
    code: parsed.data.code.toUpperCase(),
  };
  db.departments.push(dept);
  saveDatabase();
  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'CREATE_DEPARTMENT',
    targetType: 'department',
    targetId: dept.id,
    details: `Created department ${dept.name} (${dept.code})`,
  });
  res.status(201).json(dept);
});

app.delete('/api/departments/:id', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const idx = db.departments.findIndex((d) => d.id === req.params.id);
  if (idx === -1) return res.status(404).json({ error: 'Department not found.' });
  const [removed] = db.departments.splice(idx, 1);
  saveDatabase();
  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'DELETE_DEPARTMENT',
    targetType: 'department',
    targetId: removed.id,
    details: `Removed department ${removed.name}`,
  });
  res.json({ ok: true });
});

app.post('/api/courses', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    code: z.string().min(2).max(25),
    name: z.string().min(2).max(150),
    departmentId: z.string().min(1),
    durationSemesters: z.number().int().min(1).max(12),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid course details.' });

  const db = getDb();
  const course = { id: `course-${crypto.randomUUID().slice(0, 6)}`, ...parsed.data };
  db.courses.push(course);
  saveDatabase();
  res.status(201).json(course);
});

app.post('/api/subjects', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    code: z.string().min(2).max(20),
    name: z.string().min(2).max(120),
    departmentId: z.string().min(1),
    courseId: z.string().min(1),
    semester: z.number().int().min(1).max(8),
    credits: z.number().int().min(1).max(10),
    teacherId: z.string().min(1),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid subject payload.' });

  const db = getDb();
  const subject = { id: `sub-${crypto.randomUUID().slice(0, 6)}`, ...parsed.data };
  db.subjects.push(subject);
  saveDatabase();
  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'CREATE_SUBJECT',
    targetType: 'subject',
    targetId: subject.id,
    details: `Created subject ${subject.code} ${subject.name}`,
  });
  res.status(201).json(subject);
});

app.patch('/api/subjects/:id', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const subj = db.subjects.find((s) => s.id === req.params.id);
  if (!subj) return res.status(404).json({ error: 'Subject not found.' });
  if (typeof req.body.teacherId === 'string') subj.teacherId = req.body.teacherId;
  if (typeof req.body.credits === 'number') subj.credits = req.body.credits;
  if (typeof req.body.name === 'string') subj.name = req.body.name;
  saveDatabase();
  res.json(subj);
});

// ============================================================================
// 3. STUDENTS & TEACHERS MANAGEMENT
// ============================================================================

app.get('/api/students', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  let students = db.students;
  if (req.query.departmentId) {
    students = students.filter((s) => s.departmentId === req.query.departmentId);
  }
  if (req.query.semester) {
    students = students.filter((s) => s.semester === Number(req.query.semester));
  }
  res.json(students);
});

app.post('/api/students', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    name: z.string().min(2).max(100),
    email: z.string().email(),
    password: z.string().min(6).max(128).optional(),
    departmentId: z.string().min(1),
    courseId: z.string().min(1),
    semester: z.number().int().min(1).max(8),
    rollNumber: z.string().min(1).max(30),
    phone: z.string().max(30).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid student fields.' });

  const db = getDb();
  if (db.users.some((u) => u.email.toLowerCase() === parsed.data.email.toLowerCase())) {
    return res.status(409).json({ error: 'Email already exists.' });
  }
  const dept = db.departments.find((d) => d.id === parsed.data.departmentId);
  const userId = `user-student-${crypto.randomUUID().slice(0, 8)}`;
  const password = parsed.data.password || crypto.randomBytes(12).toString('hex');

  db.users.push({
    id: userId,
    email: parsed.data.email.toLowerCase(),
    name: parsed.data.name.trim(),
    role: 'student',
    active: true,
    departmentId: parsed.data.departmentId,
    phone: parsed.data.phone || '',
    createdAt: new Date().toISOString(),
    passwordHash: hashPassword(password),
  });

  const num = db.students.length + 1;
  const student = {
    id: `student-${crypto.randomUUID().slice(0, 6)}`,
    userId,
    studentCode: `SF-2026-${dept?.code || 'GEN'}-${String(num).padStart(3, '0')}`,
    name: parsed.data.name.trim(),
    email: parsed.data.email.toLowerCase(),
    departmentId: parsed.data.departmentId,
    courseId: parsed.data.courseId,
    semester: parsed.data.semester,
    rollNumber: parsed.data.rollNumber,
    batch: '2026-2030',
    phone: parsed.data.phone || '',
    guardianName: '',
    guardianPhone: '',
    address: '',
    bloodGroup: 'O+',
    dateOfBirth: '2006-01-01',
    active: true,
  };
  db.students.push(student);
  saveDatabase();

  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'CREATE_STUDENT',
    targetType: 'student',
    targetId: student.id,
    details: `Added student ${student.name} (${student.studentCode})`,
  });
  res.status(201).json(student);
});

app.patch('/api/students/:id', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const student = db.students.find((s) => s.id === req.params.id);
  if (!student) return res.status(404).json({ error: 'Student not found.' });

  const { name, semester, departmentId, courseId, active, phone } = req.body;
  if (typeof name === 'string') student.name = name.trim();
  if (typeof semester === 'number') student.semester = semester;
  if (typeof departmentId === 'string') student.departmentId = departmentId;
  if (typeof courseId === 'string') student.courseId = courseId;
  if (typeof phone === 'string') student.phone = phone;
  if (typeof active === 'boolean') {
    student.active = active;
    const u = db.users.find((usr) => usr.id === student.userId);
    if (u) u.active = active;
  }
  saveDatabase();

  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'UPDATE_STUDENT',
    targetType: 'student',
    targetId: student.id,
    details: `Updated student ${student.name} (active=${student.active})`,
  });
  res.json(student);
});

app.get('/api/teachers', authGuard, (_req, res) => {
  const db = getDb();
  res.json(db.teachers);
});

app.post('/api/teachers', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    name: z.string().min(2).max(100),
    email: z.string().email(),
    password: z.string().min(6).max(128).optional(),
    departmentId: z.string().min(1),
    designation: z.string().min(2).max(100),
    specialization: z.string().min(2).max(150),
    phone: z.string().max(30).optional(),
    officeRoom: z.string().max(60).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid teacher fields.' });

  const db = getDb();
  if (db.users.some((u) => u.email.toLowerCase() === parsed.data.email.toLowerCase())) {
    return res.status(409).json({ error: 'Email already exists.' });
  }
  const dept = db.departments.find((d) => d.id === parsed.data.departmentId);
  const userId = `user-teacher-${crypto.randomUUID().slice(0, 8)}`;
  const password = parsed.data.password || crypto.randomBytes(12).toString('hex');

  db.users.push({
    id: userId,
    email: parsed.data.email.toLowerCase(),
    name: parsed.data.name.trim(),
    role: 'teacher',
    active: true,
    departmentId: parsed.data.departmentId,
    phone: parsed.data.phone || '',
    createdAt: new Date().toISOString(),
    passwordHash: hashPassword(password),
  });

  const num = db.teachers.length + 1;
  const teacher = {
    id: `teacher-${crypto.randomUUID().slice(0, 6)}`,
    userId,
    employeeCode: `FAC-${dept?.code || 'GEN'}-${100 + num}`,
    name: parsed.data.name.trim(),
    email: parsed.data.email.toLowerCase(),
    departmentId: parsed.data.departmentId,
    designation: parsed.data.designation,
    specialization: parsed.data.specialization,
    phone: parsed.data.phone || '',
    officeRoom: parsed.data.officeRoom || 'Faculty Wing',
    active: true,
  };
  db.teachers.push(teacher);
  saveDatabase();

  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'CREATE_TEACHER',
    targetType: 'teacher',
    targetId: teacher.id,
    details: `Added faculty member ${teacher.name} (${teacher.employeeCode})`,
  });
  res.status(201).json(teacher);
});

app.patch('/api/teachers/:id', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const teacher = db.teachers.find((t) => t.id === req.params.id);
  if (!teacher) return res.status(404).json({ error: 'Teacher not found.' });

  const { name, designation, departmentId, active, specialization, officeRoom } = req.body;
  if (typeof name === 'string') teacher.name = name.trim();
  if (typeof designation === 'string') teacher.designation = designation;
  if (typeof departmentId === 'string') teacher.departmentId = departmentId;
  if (typeof specialization === 'string') teacher.specialization = specialization;
  if (typeof officeRoom === 'string') teacher.officeRoom = officeRoom;
  if (typeof active === 'boolean') {
    teacher.active = active;
    const u = db.users.find((usr) => usr.id === teacher.userId);
    if (u) u.active = active;
  }
  saveDatabase();
  res.json(teacher);
});

// ============================================================================
// 4. ROLE DASHBOARDS
// ============================================================================

app.get('/api/dashboard/student', authGuard, requireRole('student'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const student = db.students.find((s) => s.userId === req.authUser!.userId);
  if (!student) return res.status(404).json({ error: 'Student profile not found.' });

  const attendanceSummary = computeStudentAttendanceSummary(student.id);
  const { semesterSummaries, cgpa } = computeStudentSGPAAndCGPA(student.id);

  const classAssignments = db.assignments.filter(
    (a) => a.departmentId === student.departmentId && a.semester === student.semester
  );
  const mySubmissions = db.submissions.filter((s) => s.studentId === student.id);
  const subMap = new Map(mySubmissions.map((s) => [s.assignmentId, s]));

  const pendingAssignments = classAssignments.filter((a) => !subMap.has(a.id));
  const completedAssignments = classAssignments.filter((a) => subMap.has(a.id));

  const todayName = new Date().toLocaleDateString('en-US', { weekday: 'long' });
  const todayTimetable = db.timetable.filter(
    (t) =>
      t.departmentId === student.departmentId &&
      t.semester === student.semester &&
      t.day === todayName
  );

  const upcomingExams = db.examinations.filter(
    (e) =>
      e.departmentId === student.departmentId &&
      e.semester === student.semester &&
      e.examDate >= new Date().toISOString().slice(0, 10)
  );

  const subjectPerformance = db.results
    .filter((r) => r.studentId === student.id && r.published && r.semester === student.semester)
    .map((r) => {
      const subj = db.subjects.find((s) => s.id === r.subjectId);
      return {
        subjectCode: subj?.code || r.subjectId,
        subjectName: subj?.name || r.subjectId,
        percentage: r.percentage,
        grade: r.grade,
        marksObtained: r.marksObtained,
        maxMarks: r.maxMarks,
      };
    });

  const notices = db.notices
    .filter((n) => n.targetRole === 'all' || n.targetRole === 'student')
    .slice(0, 5);

  const upcomingEvents = db.academicCalendar
    .filter((e) => e.date >= new Date().toISOString().slice(0, 10))
    .slice(0, 5);

  res.json({
    student,
    attendanceSummary,
    cgpa,
    semesterSummaries,
    pendingAssignmentsCount: pendingAssignments.length,
    completedAssignmentsCount: completedAssignments.length,
    pendingAssignments,
    upcomingExams,
    todayTimetable,
    subjectPerformance,
    notices,
    upcomingEvents,
  });
});

app.get('/api/dashboard/teacher', authGuard, requireRole('teacher'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const teacher = db.teachers.find((t) => t.userId === req.authUser!.userId);
  if (!teacher) return res.status(404).json({ error: 'Teacher profile not found.' });

  const mySubjects = db.subjects.filter((s) => s.teacherId === teacher.id);
  const mySubjectIds = new Set(mySubjects.map((s) => s.id));
  const myAssignments = db.assignments.filter((a) => a.teacherId === teacher.id);
  const myAssignmentIds = new Set(myAssignments.map((a) => a.id));

  const pendingEvaluations = db.submissions.filter(
    (sub) => myAssignmentIds.has(sub.assignmentId) && sub.status !== 'evaluated'
  );
  const openDoubts = db.doubts.filter(
    (d) => (d.teacherId === teacher.id || mySubjectIds.has(d.subjectId)) && d.status !== 'resolved' && d.status !== 'answered'
  );
  const pendingLeaves = db.leaveApplications.filter((l) => l.status === 'pending');

  const myStudents = db.students.filter((s) =>
    mySubjects.some((sub) => sub.departmentId === s.departmentId && sub.semester === s.semester)
  );

  const todayName = new Date().toLocaleDateString('en-US', { weekday: 'long' });
  const todayClasses = db.timetable.filter((t) => t.teacherId === teacher.id && t.day === todayName);

  const subjectAttendanceStats = mySubjects.map((subj) => {
    const records = db.attendance.filter((a) => a.subjectId === subj.id);
    const present = records.filter((r) => r.status === 'present').length;
    return {
      subjectCode: subj.code,
      subjectName: subj.name,
      attendancePct: records.length > 0 ? Number(((present / records.length) * 100).toFixed(1)) : 0,
      totalRecords: records.length,
    };
  });

  res.json({
    teacher,
    mySubjects,
    totalStudents: myStudents.length,
    pendingEvaluationsCount: pendingEvaluations.length,
    openDoubtsCount: openDoubts.length,
    pendingLeavesCount: pendingLeaves.length,
    todayClasses,
    subjectAttendanceStats,
    recentNotices: db.notices.slice(0, 4),
  });
});

app.get('/api/dashboard/admin', authGuard, requireRole('admin'), (_req, res) => {
  const db = getDb();
  const activeUsers = db.users.filter((u) => u.active).length;

  const deptStats = db.departments.map((d) => ({
    code: d.code,
    name: d.name,
    students: db.students.filter((s) => s.departmentId === d.id).length,
    teachers: db.teachers.filter((t) => t.departmentId === d.id).length,
    subjects: db.subjects.filter((sub) => sub.departmentId === d.id).length,
  }));

  const totalAtt = db.attendance.length;
  const presentAtt = db.attendance.filter((a) => a.status === 'present').length;
  const overallAttendancePct = totalAtt > 0 ? Number(((presentAtt / totalAtt) * 100).toFixed(1)) : 0;

  const totalSubmissions = db.submissions.length;
  const evaluatedSubmissions = db.submissions.filter((s) => s.status === 'evaluated').length;

  const publishedResults = db.results.filter((r) => r.published);
  const avgMarksPct =
    publishedResults.length > 0
      ? Number(
          (
            publishedResults.reduce((acc, r) => acc + r.percentage, 0) / publishedResults.length
          ).toFixed(1)
        )
      : 0;

  res.json({
    totals: {
      students: db.students.length,
      teachers: db.teachers.length,
      departments: db.departments.length,
      courses: db.courses.length,
      subjects: db.subjects.length,
      activeUsers,
    },
    overallAttendancePct,
    assignmentStats: {
      totalAssignments: db.assignments.length,
      totalSubmissions,
      evaluatedSubmissions,
    },
    examStats: {
      totalExams: db.examinations.length,
      publishedExams: db.examinations.filter((e) => e.published).length,
      avgMarksPct,
    },
    deptStats,
    recentAuditLogs: db.auditLogs.slice(0, 8),
    openComplaintsCount: db.complaints.filter((c) => c.status !== 'resolved').length,
  });
});

// ============================================================================
// 5. ATTENDANCE & QR CHECK-IN
// ============================================================================

app.get('/api/attendance', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;

  if (user.role === 'student') {
    const student = db.students.find((s) => s.userId === user.id);
    if (!student) return res.status(404).json({ error: 'Student not found.' });
    const summary = computeStudentAttendanceSummary(student.id);
    const records = db.attendance
      .filter((a) => a.studentId === student.id)
      .sort((a, b) => b.date.localeCompare(a.date));
    return res.json({ summary, records });
  }

  let records = db.attendance;
  if (req.query.subjectId) records = records.filter((r) => r.subjectId === req.query.subjectId);
  if (req.query.date) records = records.filter((r) => r.date === req.query.date);
  if (req.query.studentId) records = records.filter((r) => r.studentId === req.query.studentId);

  res.json({ records: records.slice(0, 500) });
});

app.post('/api/attendance/mark', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    subjectId: z.string().min(1),
    date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
    sessionSlot: z.string().min(1).max(40),
    entries: z.array(
      z.object({
        studentId: z.string().min(1),
        status: z.enum(['present', 'absent', 'leave']),
      })
    ),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid attendance payload.' });

  const db = getDb();
  const actor = getUserById(req.authUser!.userId)!;
  const teacher = db.teachers.find((t) => t.userId === actor.id);
  const subject = db.subjects.find((s) => s.id === parsed.data.subjectId);
  if (!subject) return res.status(404).json({ error: 'Subject not found.' });

  if (actor.role === 'teacher' && teacher && subject.teacherId !== teacher.id) {
    return res.status(403).json({ error: 'You are only authorized to mark attendance for your assigned subjects.' });
  }

  const nowIso = new Date().toISOString();
  let updatedCount = 0;

  for (const entry of parsed.data.entries) {
    // Prevent duplicate record for same student + subject + date
    const existing = db.attendance.find(
      (a) =>
        a.studentId === entry.studentId &&
        a.subjectId === parsed.data.subjectId &&
        a.date === parsed.data.date
    );
    if (existing) {
      existing.status = entry.status;
      existing.sessionSlot = parsed.data.sessionSlot;
      existing.updatedAt = nowIso;
    } else {
      db.attendance.push({
        id: `att-${entry.studentId}-${parsed.data.subjectId}-${parsed.data.date}`,
        studentId: entry.studentId,
        subjectId: parsed.data.subjectId,
        teacherId: teacher?.id || subject.teacherId,
        date: parsed.data.date,
        sessionSlot: parsed.data.sessionSlot,
        status: entry.status,
        markedVia: 'manual',
        updatedAt: nowIso,
      });
    }
    updatedCount += 1;

    if (entry.status === 'absent') {
      const summary = computeStudentAttendanceSummary(entry.studentId);
      const subjStat = summary.subjectBreakdown.find((s) => s.subjectId === parsed.data.subjectId);
      if (subjStat && subjStat.lowAttendance) {
        const student = db.students.find((st) => st.id === entry.studentId);
        if (student) {
          addNotification({
            userId: student.userId,
            category: 'attendance',
            title: `Low Attendance Warning: ${subject.name}`,
            message: `Your attendance in ${subject.code} is ${subjStat.percentage}% (below 75%).`,
            link: '/attendance',
          });
        }
      }
    }
  }

  saveDatabase();
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'MARK_ATTENDANCE',
    targetType: 'subject',
    targetId: subject.id,
    details: `Saved attendance for ${subject.code} on ${parsed.data.date} (${updatedCount} students).`,
  });

  res.json({ ok: true, updatedCount });
});

app.post('/api/attendance/qr-session', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    subjectId: z.string().min(1),
    date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
    sessionSlot: z.string().min(1),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid QR session details.' });

  const db = getDb();
  const teacher = db.teachers.find((t) => t.userId === req.authUser!.userId);
  const code = crypto.randomBytes(3).toString('hex').toUpperCase();
  const session = {
    id: `qr-${crypto.randomUUID().slice(0, 6)}`,
    code,
    subjectId: parsed.data.subjectId,
    teacherId: teacher?.id || 'admin',
    date: parsed.data.date,
    sessionSlot: parsed.data.sessionSlot,
    createdAt: new Date().toISOString(),
    expiresAt: new Date(Date.now() + 30 * 60 * 1000).toISOString(),
  };
  db.attendanceQRSessions.unshift(session);
  saveDatabase();
  res.status(201).json(session);
});

app.post('/api/attendance/qr-checkin', authGuard, requireRole('student'), (req: AuthenticatedRequest, res) => {
  const code = String(req.body.code || '').trim().toUpperCase();
  if (!code) return res.status(400).json({ error: 'QR session code is required.' });

  const db = getDb();
  const student = db.students.find((s) => s.userId === req.authUser!.userId);
  if (!student) return res.status(404).json({ error: 'Student profile not found.' });

  const session = db.attendanceQRSessions.find((s) => s.code === code);
  if (!session) return res.status(404).json({ error: 'Invalid QR attendance code.' });
  if (new Date(session.expiresAt) < new Date()) {
    return res.status(410).json({ error: 'This QR attendance session has expired.' });
  }

  const existing = db.attendance.find(
    (a) =>
      a.studentId === student.id &&
      a.subjectId === session.subjectId &&
      a.date === session.date
  );
  if (existing) {
    return res.status(409).json({ error: 'Attendance already recorded for this session.' });
  }

  db.attendance.push({
    id: `att-${student.id}-${session.subjectId}-${session.date}`,
    studentId: student.id,
    subjectId: session.subjectId,
    teacherId: session.teacherId,
    date: session.date,
    sessionSlot: session.sessionSlot,
    status: 'present',
    markedVia: 'qr',
    updatedAt: new Date().toISOString(),
  });
  saveDatabase();
  res.json({ ok: true, message: 'QR attendance checked in successfully.' });
});

// ============================================================================
// 6. ASSIGNMENTS & SUBMISSIONS
// ============================================================================

app.get('/api/assignments', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;

  if (user.role === 'student') {
    const student = db.students.find((s) => s.userId === user.id);
    if (!student) return res.status(404).json({ error: 'Student not found.' });
    const items = db.assignments
      .filter((a) => a.departmentId === student.departmentId && a.semester === student.semester)
      .map((a) => {
        const sub = db.submissions.find((s) => s.assignmentId === a.id && s.studentId === student.id);
        return { ...a, mySubmission: sub || null };
      });
    return res.json(items);
  }

  const teacher = db.teachers.find((t) => t.userId === user.id);
  const items = db.assignments
    .filter((a) => user.role === 'admin' || !teacher || a.teacherId === teacher.id)
    .map((a) => {
      const subs = db.submissions.filter((s) => s.assignmentId === a.id);
      return {
        ...a,
        submissionCount: subs.length,
        evaluatedCount: subs.filter((s) => s.status === 'evaluated').length,
      };
    });
  res.json(items);
});

app.post(
  '/api/assignments',
  authGuard,
  requireRole('teacher', 'admin'),
  upload.single('referenceFile'),
  (req: AuthenticatedRequest, res) => {
    const schema = z.object({
      title: z.string().min(3).max(160),
      description: z.string().min(5).max(2000),
      subjectId: z.string().min(1),
      deadline: z.string().min(8),
      maxMarks: z.coerce.number().int().min(1).max(200),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: 'Invalid assignment fields.' });

    const db = getDb();
    const subject = db.subjects.find((s) => s.id === parsed.data.subjectId);
    if (!subject) return res.status(404).json({ error: 'Subject not found.' });

    const teacher = db.teachers.find((t) => t.userId === req.authUser!.userId);
    const assignment = {
      id: `assign-${crypto.randomUUID().slice(0, 6)}`,
      title: parsed.data.title.trim(),
      description: parsed.data.description.trim(),
      subjectId: subject.id,
      teacherId: teacher?.id || subject.teacherId,
      departmentId: subject.departmentId,
      semester: subject.semester,
      deadline: new Date(parsed.data.deadline).toISOString(),
      maxMarks: parsed.data.maxMarks,
      referenceFileName: req.file?.originalname,
      referenceFileUrl: req.file ? `/api/files/${req.file.filename}` : undefined,
      createdAt: new Date().toISOString(),
    };
    db.assignments.unshift(assignment);
    saveDatabase();

    // Notify eligible students
    db.students
      .filter((s) => s.departmentId === subject.departmentId && s.semester === subject.semester)
      .forEach((s) => {
        addNotification({
          userId: s.userId,
          category: 'assignment',
          title: `New Assignment: ${assignment.title}`,
          message: `${subject.code} · Due ${assignment.deadline.slice(0, 10)} (${assignment.maxMarks} marks)`,
          link: '/assignments',
        });
      });

    res.status(201).json(assignment);
  }
);

app.get('/api/assignments/:id/submissions', authGuard, requireRole('teacher', 'admin'), (req, res) => {
  const db = getDb();
  const subs = db.submissions
    .filter((s) => s.assignmentId === req.params.id)
    .map((s) => {
      const stu = db.students.find((st) => st.id === s.studentId);
      return {
        ...s,
        studentName: stu?.name || s.studentId,
        studentCode: stu?.studentCode || '',
      };
    });
  res.json(subs);
});

app.post(
  '/api/assignments/:id/submit',
  authGuard,
  requireRole('student'),
  upload.single('file'),
  (req: AuthenticatedRequest, res) => {
    const db = getDb();
    const student = db.students.find((s) => s.userId === req.authUser!.userId);
    if (!student) return res.status(404).json({ error: 'Student not found.' });

    const assignment = db.assignments.find((a) => a.id === req.params.id);
    if (!assignment) return res.status(404).json({ error: 'Assignment not found.' });
    if (!req.file && !req.body.notes) {
      return res.status(400).json({ error: 'Please attach a file or submission notes.' });
    }

    const isLate = new Date() > new Date(assignment.deadline);
    const existing = db.submissions.find(
      (s) => s.assignmentId === assignment.id && s.studentId === student.id
    );
    if (existing && existing.status === 'evaluated') {
      return res.status(409).json({ error: 'Assignment has already been evaluated.' });
    }

    const submission = {
      id: existing?.id || `subm-${crypto.randomUUID().slice(0, 6)}`,
      assignmentId: assignment.id,
      studentId: student.id,
      fileName: req.file?.originalname || existing?.fileName || 'text_submission.txt',
      fileUrl: req.file ? `/api/files/${req.file.filename}` : existing?.fileUrl || '',
      notes: String(req.body.notes || ''),
      submittedAt: new Date().toISOString(),
      status: (isLate ? 'late' : 'submitted') as 'late' | 'submitted',
    };

    if (existing) {
      Object.assign(existing, submission);
    } else {
      db.submissions.unshift(submission);
    }
    saveDatabase();
    res.status(201).json(submission);
  }
);

app.patch('/api/submissions/:id/evaluate', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    marksObtained: z.coerce.number().min(0),
    feedback: z.string().max(1000).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid evaluation marks.' });

  const db = getDb();
  const sub = db.submissions.find((s) => s.id === req.params.id);
  if (!sub) return res.status(404).json({ error: 'Submission not found.' });
  const assignment = db.assignments.find((a) => a.id === sub.assignmentId);
  if (assignment && parsed.data.marksObtained > assignment.maxMarks) {
    return res.status(400).json({ error: `Marks cannot exceed maximum marks (${assignment.maxMarks}).` });
  }

  const actor = getUserById(req.authUser!.userId)!;
  const teacher = db.teachers.find((t) => t.userId === actor.id);

  sub.marksObtained = parsed.data.marksObtained;
  sub.feedback = parsed.data.feedback || '';
  sub.status = 'evaluated';
  sub.evaluatedAt = new Date().toISOString();
  sub.evaluatedBy = teacher?.id || actor.id;
  saveDatabase();

  const student = db.students.find((s) => s.id === sub.studentId);
  if (student && assignment) {
    addNotification({
      userId: student.userId,
      category: 'assignment',
      title: `Assignment Evaluated: ${assignment.title}`,
      message: `Scored ${sub.marksObtained}/${assignment.maxMarks}. ${sub.feedback ? 'Feedback added.' : ''}`,
      link: '/assignments',
    });
  }

  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'EVALUATE_SUBMISSION',
    targetType: 'submission',
    targetId: sub.id,
    details: `Evaluated submission ${sub.id} with ${sub.marksObtained} marks.`,
  });

  res.json(sub);
});

// ============================================================================
// 7. EXAMINATIONS, RESULTS & CONFIGURABLE GRADING RULES
// ============================================================================

app.get('/api/exams', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;

  if (user.role === 'student') {
    const student = db.students.find((s) => s.userId === user.id);
    if (!student) return res.status(404).json({ error: 'Student not found.' });

    const exams = db.examinations.filter(
      (e) => e.departmentId === student.departmentId && e.semester === student.semester
    );
    const results = db.results.filter((r) => r.studentId === student.id && r.published);
    const { semesterSummaries, cgpa } = computeStudentSGPAAndCGPA(student.id);
    return res.json({ exams, results, semesterSummaries, cgpa, gradingRules: db.gradingRules });
  }

  res.json({
    exams: db.examinations,
    results: db.results,
    gradingRules: db.gradingRules,
  });
});

app.post('/api/exams', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    title: z.string().min(3).max(150),
    examType: z.enum(['Mid-Term', 'End-Term', 'Practical', 'Internal']),
    subjectId: z.string().min(1),
    examDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
    startTime: z.string().min(3),
    endTime: z.string().min(3),
    room: z.string().min(1).max(60),
    maxMarks: z.coerce.number().int().min(10).max(200),
    passingMarks: z.coerce.number().int().min(1).max(200),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid exam schedule fields.' });

  const db = getDb();
  const subject = db.subjects.find((s) => s.id === parsed.data.subjectId);
  if (!subject) return res.status(404).json({ error: 'Subject not found.' });

  const exam = {
    id: `exam-${crypto.randomUUID().slice(0, 6)}`,
    title: parsed.data.title.trim(),
    examType: parsed.data.examType,
    subjectId: subject.id,
    departmentId: subject.departmentId,
    semester: subject.semester,
    examDate: parsed.data.examDate,
    startTime: parsed.data.startTime,
    endTime: parsed.data.endTime,
    room: parsed.data.room,
    maxMarks: parsed.data.maxMarks,
    passingMarks: parsed.data.passingMarks,
    published: false,
  };
  db.examinations.unshift(exam);
  saveDatabase();

  db.students
    .filter((s) => s.departmentId === subject.departmentId && s.semester === subject.semester)
    .forEach((s) => {
      addNotification({
        userId: s.userId,
        category: 'exam',
        title: `Exam Scheduled: ${exam.title}`,
        message: `${exam.examDate} (${exam.startTime}–${exam.endTime}) · ${exam.room}`,
        link: '/exams',
      });
    });

  res.status(201).json(exam);
});

app.post('/api/results/bulk', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    examinationId: z.string().min(1),
    publish: z.boolean().optional(),
    entries: z.array(
      z.object({
        studentId: z.string().min(1),
        marksObtained: z.coerce.number().min(0),
      })
    ),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid marks payload.' });

  const db = getDb();
  const exam = db.examinations.find((e) => e.id === parsed.data.examinationId);
  if (!exam) return res.status(404).json({ error: 'Examination not found.' });

  const actor = getUserById(req.authUser!.userId)!;
  const nowIso = new Date().toISOString();
  const shouldPublish = parsed.data.publish ?? exam.published;

  if (parsed.data.publish !== undefined) {
    exam.published = parsed.data.publish;
  }

  for (const entry of parsed.data.entries) {
    if (entry.marksObtained > exam.maxMarks) continue;
    const pct = Number(((entry.marksObtained / exam.maxMarks) * 100).toFixed(2));
    const computed = computeGradeForPercentage(pct, db.gradingRules);

    const existing = db.results.find(
      (r) => r.examinationId === exam.id && r.studentId === entry.studentId
    );
    if (existing) {
      existing.marksObtained = entry.marksObtained;
      existing.percentage = pct;
      existing.grade = computed.grade;
      existing.gradePoint = computed.gradePoint;
      existing.status = computed.status;
      existing.published = shouldPublish;
      existing.updatedAt = nowIso;
    } else {
      db.results.push({
        id: `res-${crypto.randomUUID().slice(0, 6)}`,
        examinationId: exam.id,
        studentId: entry.studentId,
        subjectId: exam.subjectId,
        semester: exam.semester,
        marksObtained: entry.marksObtained,
        maxMarks: exam.maxMarks,
        percentage: pct,
        grade: computed.grade,
        gradePoint: computed.gradePoint,
        status: computed.status,
        published: shouldPublish,
        updatedAt: nowIso,
      });
    }

    if (shouldPublish) {
      const stu = db.students.find((s) => s.id === entry.studentId);
      if (stu) {
        addNotification({
          userId: stu.userId,
          category: 'exam',
          title: `Result Published: ${exam.title}`,
          message: `Score: ${entry.marksObtained}/${exam.maxMarks} (${pct}% · Grade ${computed.grade})`,
          link: '/exams',
        });
      }
    }
  }

  saveDatabase();
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'UPDATE_EXAM_MARKS',
    targetType: 'examination',
    targetId: exam.id,
    details: `Saved marks for ${parsed.data.entries.length} students in ${exam.title} (published=${shouldPublish}).`,
  });

  res.json({ ok: true });
});

app.put('/api/grading-rules', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    rules: z.array(
      z.object({
        id: z.string(),
        grade: z.string().min(1).max(5),
        minPercentage: z.number().min(0).max(100),
        maxPercentage: z.number().min(0).max(100),
        gradePoint: z.number().min(0).max(10),
        remark: z.string().max(40),
      })
    ),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid grading rules configuration.' });

  const db = getDb();
  db.gradingRules = parsed.data.rules;
  // Recompute existing results using new grading policy
  for (const r of db.results) {
    const computed = computeGradeForPercentage(r.percentage, db.gradingRules);
    r.grade = computed.grade;
    r.gradePoint = computed.gradePoint;
    r.status = computed.status;
  }
  saveDatabase();

  const actor = getUserById(req.authUser!.userId)!;
  addAuditLog({
    actorId: actor.id,
    actorName: actor.name,
    actorRole: actor.role,
    action: 'UPDATE_GRADING_RULES',
    targetType: 'system',
    targetId: 'gradingRules',
    details: `Updated institutional grading rules (${db.gradingRules.length} bands) and recalculated GPAs.`,
  });

  res.json(db.gradingRules);
});

// ============================================================================
// 8. TIMETABLE & ACADEMIC CALENDAR
// ============================================================================

app.get('/api/timetable', authGuard, (req, res) => {
  const db = getDb();
  let slots = db.timetable;
  if (req.query.departmentId) slots = slots.filter((s) => s.departmentId === req.query.departmentId);
  if (req.query.semester) slots = slots.filter((s) => s.semester === Number(req.query.semester));
  res.json({ timetable: slots, events: db.academicCalendar });
});

app.post('/api/timetable', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    day: z.enum(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']),
    startTime: z.string().min(4),
    endTime: z.string().min(4),
    subjectId: z.string().min(1),
    room: z.string().min(1).max(40),
    type: z.enum(['Lecture', 'Lab', 'Tutorial']),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid timetable slot.' });

  const db = getDb();
  const subject = db.subjects.find((s) => s.id === parsed.data.subjectId);
  if (!subject) return res.status(404).json({ error: 'Subject not found.' });

  const slot = {
    id: `tt-${crypto.randomUUID().slice(0, 6)}`,
    ...parsed.data,
    teacherId: subject.teacherId,
    departmentId: subject.departmentId,
    semester: subject.semester,
  };
  db.timetable.push(slot);
  saveDatabase();

  addNotification({
    userId: 'ALL',
    category: 'timetable',
    title: `Timetable Updated: ${subject.code} (${slot.day})`,
    message: `${subject.name} scheduled ${slot.startTime}–${slot.endTime} in ${slot.room}.`,
    link: '/timetable',
  });

  res.status(201).json(slot);
});

app.delete('/api/timetable/:id', authGuard, requireRole('teacher', 'admin'), (req, res) => {
  const db = getDb();
  const idx = db.timetable.findIndex((t) => t.id === req.params.id);
  if (idx === -1) return res.status(404).json({ error: 'Slot not found.' });
  db.timetable.splice(idx, 1);
  saveDatabase();
  res.json({ ok: true });
});

app.post('/api/calendar', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    title: z.string().min(2).max(140),
    description: z.string().max(600),
    date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
    category: z.enum(['Exam', 'Holiday', 'Workshop', 'Event', 'Deadline']),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid calendar event.' });

  const db = getDb();
  const event = {
    id: `evt-${crypto.randomUUID().slice(0, 6)}`,
    ...parsed.data,
    createdBy: req.authUser!.userId,
  };
  db.academicCalendar.push(event);
  saveDatabase();

  addNotification({
    userId: 'ALL',
    category: 'timetable',
    title: `Calendar Event: ${event.title}`,
    message: `${event.category} on ${event.date}`,
    link: '/timetable',
  });

  res.status(201).json(event);
});

// ============================================================================
// 9. STUDY MATERIAL & RESOURCE HUB
// ============================================================================

app.get('/api/materials', authGuard, (_req, res) => {
  const db = getDb();
  res.json(db.studyMaterials);
});

app.post(
  '/api/materials',
  authGuard,
  requireRole('teacher', 'admin'),
  upload.single('file'),
  (req: AuthenticatedRequest, res) => {
    const schema = z.object({
      title: z.string().min(2).max(160),
      description: z.string().max(600),
      subjectId: z.string().min(1),
      fileType: z.enum(['PDF', 'PPT', 'DOC', 'Notes', 'Question Paper']),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success || !req.file) {
      return res.status(400).json({ error: 'Material details and file upload are required.' });
    }

    const db = getDb();
    const subject = db.subjects.find((s) => s.id === parsed.data.subjectId);
    if (!subject) return res.status(404).json({ error: 'Subject not found.' });
    const actor = getUserById(req.authUser!.userId)!;

    const material = {
      id: `mat-${crypto.randomUUID().slice(0, 6)}`,
      title: parsed.data.title.trim(),
      description: parsed.data.description.trim(),
      subjectId: subject.id,
      departmentId: subject.departmentId,
      semester: subject.semester,
      fileType: parsed.data.fileType,
      fileName: req.file.originalname,
      fileUrl: `/api/files/${req.file.filename}`,
      fileSizeKb: Math.max(1, Math.round(req.file.size / 1024)),
      uploadedBy: actor.id,
      uploaderName: actor.name,
      uploadedAt: new Date().toISOString(),
      favoriteByUserIds: [],
    };
    db.studyMaterials.unshift(material);
    saveDatabase();

    res.status(201).json(material);
  }
);

app.post('/api/materials/:id/favorite', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const mat = db.studyMaterials.find((m) => m.id === req.params.id);
  if (!mat) return res.status(404).json({ error: 'Study material not found.' });

  const uid = req.authUser!.userId;
  const idx = mat.favoriteByUserIds.indexOf(uid);
  if (idx >= 0) {
    mat.favoriteByUserIds.splice(idx, 1);
  } else {
    mat.favoriteByUserIds.push(uid);
  }
  saveDatabase();
  res.json(mat);
});

// ============================================================================
// 10. LEAVE APPLICATION & APPROVAL SYSTEM
// ============================================================================

app.get('/api/leaves', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;

  if (user.role === 'student') {
    const student = db.students.find((s) => s.userId === user.id);
    if (!student) return res.status(404).json({ error: 'Student not found.' });
    return res.json(db.leaveApplications.filter((l) => l.studentId === student.id));
  }

  const enriched = db.leaveApplications.map((l) => {
    const stu = db.students.find((s) => s.id === l.studentId);
    return {
      ...l,
      studentName: stu?.name || l.studentId,
      studentCode: stu?.studentCode || '',
    };
  });
  res.json(enriched);
});

app.post(
  '/api/leaves',
  authGuard,
  requireRole('student'),
  upload.single('supportingFile'),
  (req: AuthenticatedRequest, res) => {
    const schema = z.object({
      fromDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
      toDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
      reason: z.string().min(5).max(800),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: 'Invalid leave dates or reason.' });

    const db = getDb();
    const student = db.students.find((s) => s.userId === req.authUser!.userId);
    if (!student) return res.status(404).json({ error: 'Student not found.' });

    const nowIso = new Date().toISOString();
    const leave = {
      id: `leave-${crypto.randomUUID().slice(0, 6)}`,
      studentId: student.id,
      fromDate: parsed.data.fromDate,
      toDate: parsed.data.toDate,
      reason: parsed.data.reason.trim(),
      supportingFileName: req.file?.originalname,
      supportingFileUrl: req.file ? `/api/files/${req.file.filename}` : undefined,
      status: 'pending' as const,
      createdAt: nowIso,
      updatedAt: nowIso,
    };
    db.leaveApplications.unshift(leave);
    saveDatabase();
    res.status(201).json(leave);
  }
);

app.patch('/api/leaves/:id', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    status: z.enum(['approved', 'rejected']),
    remarks: z.string().max(400).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid leave review status.' });

  const db = getDb();
  const leave = db.leaveApplications.find((l) => l.id === req.params.id);
  if (!leave) return res.status(404).json({ error: 'Leave application not found.' });

  const actor = getUserById(req.authUser!.userId)!;
  leave.status = parsed.data.status;
  leave.remarks = parsed.data.remarks || '';
  leave.reviewedBy = actor.id;
  leave.reviewerName = actor.name;
  leave.updatedAt = new Date().toISOString();
  saveDatabase();

  const student = db.students.find((s) => s.id === leave.studentId);
  if (student) {
    addNotification({
      userId: student.userId,
      category: 'leave',
      title: `Leave Application ${leave.status === 'approved' ? 'Approved' : 'Rejected'}`,
      message: `${leave.fromDate} to ${leave.toDate}${leave.remarks ? ` · "${leave.remarks}"` : ''}`,
      link: '/leaves',
    });
  }

  res.json(leave);
});

// ============================================================================
// 11. COMPLAINTS, FEEDBACK & DOUBT MANAGEMENT
// ============================================================================

app.get('/api/complaints', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;
  if (user.role === 'student') {
    return res.json(db.complaints.filter((c) => c.userId === user.id));
  }
  res.json(db.complaints);
});

app.post(
  '/api/complaints',
  authGuard,
  upload.single('attachment'),
  (req: AuthenticatedRequest, res) => {
    const schema = z.object({
      category: z.enum(['Academic', 'Infrastructure', 'Hostel', 'Examination', 'IT Support', 'Other']),
      subject: z.string().min(3).max(160),
      description: z.string().min(5).max(1500),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: 'Invalid complaint fields.' });

    const db = getDb();
    const actor = getUserById(req.authUser!.userId)!;
    const nowIso = new Date().toISOString();
    const item = {
      id: `comp-${crypto.randomUUID().slice(0, 6)}`,
      userId: actor.id,
      reporterName: actor.name,
      category: parsed.data.category,
      subject: parsed.data.subject.trim(),
      description: parsed.data.description.trim(),
      attachmentName: req.file?.originalname,
      attachmentUrl: req.file ? `/api/files/${req.file.filename}` : undefined,
      status: 'open' as const,
      createdAt: nowIso,
      updatedAt: nowIso,
    };
    db.complaints.unshift(item);
    saveDatabase();
    res.status(201).json(item);
  }
);

app.patch('/api/complaints/:id', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    status: z.enum(['open', 'in_progress', 'resolved']),
    response: z.string().max(1000).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid complaint update.' });

  const db = getDb();
  const comp = db.complaints.find((c) => c.id === req.params.id);
  if (!comp) return res.status(404).json({ error: 'Complaint not found.' });

  const actor = getUserById(req.authUser!.userId)!;
  comp.status = parsed.data.status;
  if (parsed.data.response !== undefined) comp.response = parsed.data.response;
  comp.respondedBy = actor.name;
  comp.updatedAt = new Date().toISOString();
  saveDatabase();

  addNotification({
    userId: comp.userId,
    category: 'system',
    title: `Complaint Update: ${comp.subject}`,
    message: `Status changed to ${comp.status.replace('_', ' ')}.`,
    link: '/complaints-doubts',
  });

  res.json(comp);
});

app.get('/api/feedback', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;

  // Keep anonymous feedback identity completely stripped from all responses
  const list = db.feedback
    .filter((f) => user.role === 'admin' || !f.userId || f.userId === user.id)
    .map((f) =>
      f.anonymous
        ? {
            id: f.id,
            anonymous: true,
            category: f.category,
            rating: f.rating,
            message: f.message,
            adminNote: f.adminNote,
            reviewed: f.reviewed,
            createdAt: f.createdAt,
            isDemo: f.isDemo,
          }
        : f
    );
  res.json(list);
});

app.post('/api/feedback', authGuard, (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    category: z.enum(['Curriculum', 'Faculty', 'Facilities', 'Portal', 'General']),
    rating: z.coerce.number().int().min(1).max(5),
    message: z.string().min(4).max(1200),
    anonymous: z.boolean(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid feedback submission.' });

  const db = getDb();
  const actor = getUserById(req.authUser!.userId)!;
  const item = {
    id: `fb-${crypto.randomUUID().slice(0, 6)}`,
    userId: parsed.data.anonymous ? undefined : actor.id,
    authorName: parsed.data.anonymous ? undefined : actor.name,
    anonymous: parsed.data.anonymous,
    category: parsed.data.category,
    rating: parsed.data.rating,
    message: parsed.data.message.trim(),
    reviewed: false,
    createdAt: new Date().toISOString(),
  };
  db.feedback.unshift(item);
  saveDatabase();
  res.status(201).json(item);
});

app.patch('/api/feedback/:id', authGuard, requireRole('admin'), (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const fb = db.feedback.find((f) => f.id === req.params.id);
  if (!fb) return res.status(404).json({ error: 'Feedback not found.' });
  fb.reviewed = true;
  if (typeof req.body.adminNote === 'string') fb.adminNote = req.body.adminNote;
  saveDatabase();
  res.json(fb);
});

app.get('/api/doubts', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;
  if (user.role === 'student') {
    const stu = db.students.find((s) => s.userId === user.id);
    return res.json(stu ? db.doubts.filter((d) => d.studentId === stu.id) : []);
  }
  if (user.role === 'teacher') {
    const teacher = db.teachers.find((t) => t.userId === user.id);
    return res.json(teacher ? db.doubts.filter((d) => d.teacherId === teacher.id) : db.doubts);
  }
  res.json(db.doubts);
});

app.post(
  '/api/doubts',
  authGuard,
  requireRole('student'),
  upload.single('attachment'),
  (req: AuthenticatedRequest, res) => {
    const schema = z.object({
      subjectId: z.string().min(1),
      question: z.string().min(5).max(1500),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: 'Please select a subject and enter your doubt.' });

    const db = getDb();
    const student = db.students.find((s) => s.userId === req.authUser!.userId);
    const subject = db.subjects.find((s) => s.id === parsed.data.subjectId);
    if (!student || !subject) return res.status(404).json({ error: 'Student or subject not found.' });

    const doubt = {
      id: `doubt-${crypto.randomUUID().slice(0, 6)}`,
      studentId: student.id,
      studentName: student.name,
      subjectId: subject.id,
      teacherId: subject.teacherId,
      question: parsed.data.question.trim(),
      attachmentName: req.file?.originalname,
      attachmentUrl: req.file ? `/api/files/${req.file.filename}` : undefined,
      status: 'open' as const,
      createdAt: new Date().toISOString(),
    };
    db.doubts.unshift(doubt);
    saveDatabase();

    const teacher = db.teachers.find((t) => t.id === subject.teacherId);
    if (teacher) {
      addNotification({
        userId: teacher.userId,
        category: 'doubt',
        title: `New Academic Doubt (${subject.code})`,
        message: `${student.name}: "${doubt.question.slice(0, 70)}..."`,
        link: '/doubts',
      });
    }

    res.status(201).json(doubt);
  }
);

app.patch('/api/doubts/:id', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const doubt = db.doubts.find((d) => d.id === req.params.id);
  if (!doubt) return res.status(404).json({ error: 'Doubt not found.' });

  const user = getUserById(req.authUser!.userId)!;
  if (user.role === 'student') {
    const stu = db.students.find((s) => s.userId === user.id);
    if (!stu || doubt.studentId !== stu.id) {
      return res.status(403).json({ error: 'Not authorized.' });
    }
    if (req.body.status === 'resolved') {
      doubt.status = 'resolved';
      saveDatabase();
      return res.json(doubt);
    }
    return res.status(403).json({ error: 'Students can only mark their own doubt as resolved.' });
  }

  if (typeof req.body.answer === 'string' && req.body.answer.trim()) {
    doubt.answer = req.body.answer.trim();
    doubt.answeredAt = new Date().toISOString();
    doubt.status = req.body.status || 'answered';
    const stu = db.students.find((s) => s.id === doubt.studentId);
    if (stu) {
      addNotification({
        userId: stu.userId,
        category: 'doubt',
        title: 'Teacher Answered Your Doubt',
        message: `${user.name} responded to your question.`,
        link: '/complaints-doubts',
      });
    }
  } else if (req.body.status) {
    doubt.status = req.body.status;
  }

  saveDatabase();
  res.json(doubt);
});

// ============================================================================
// 12. NOTICES & NOTIFICATIONS
// ============================================================================

app.get('/api/notices', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;
  const list = db.notices.filter(
    (n) => user.role === 'admin' || n.targetRole === 'all' || n.targetRole === user.role
  );
  res.json(list);
});

app.post('/api/notices', authGuard, requireRole('teacher', 'admin'), (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    title: z.string().min(3).max(160),
    content: z.string().min(5).max(2000),
    category: z.enum(['Academic', 'Examination', 'Event', 'Urgent', 'General']),
    targetRole: z.enum(['all', 'student', 'teacher']),
    pinned: z.boolean().optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Invalid notice payload.' });

  const db = getDb();
  const actor = getUserById(req.authUser!.userId)!;
  const notice = {
    id: `notice-${crypto.randomUUID().slice(0, 6)}`,
    title: parsed.data.title.trim(),
    content: parsed.data.content.trim(),
    category: parsed.data.category,
    targetRole: parsed.data.targetRole,
    pinned: Boolean(parsed.data.pinned),
    authorId: actor.id,
    authorName: actor.name,
    createdAt: new Date().toISOString(),
  };
  db.notices.unshift(notice);
  saveDatabase();

  addNotification({
    userId: 'ALL',
    category: 'notice',
    title: `Notice: ${notice.title}`,
    message: notice.content.slice(0, 120),
    link: '/notifications',
  });

  res.status(201).json(notice);
});

app.delete('/api/notices/:id', authGuard, requireRole('teacher', 'admin'), (req, res) => {
  const db = getDb();
  const idx = db.notices.findIndex((n) => n.id === req.params.id);
  if (idx === -1) return res.status(404).json({ error: 'Notice not found.' });
  db.notices.splice(idx, 1);
  saveDatabase();
  res.json({ ok: true });
});

app.get('/api/notifications', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const uid = req.authUser!.userId;
  const mine = db.notifications
    .filter((n) => n.userId === uid || n.userId === 'ALL')
    .map((n) => ({
      ...n,
      read: n.readByUserIds.includes(uid),
    }));
  res.json(mine);
});

app.post('/api/notifications/read-all', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const uid = req.authUser!.userId;
  for (const n of db.notifications) {
    if ((n.userId === uid || n.userId === 'ALL') && !n.readByUserIds.includes(uid)) {
      n.readByUserIds.push(uid);
    }
  }
  saveDatabase();
  res.json({ ok: true });
});

app.patch('/api/notifications/:id/read', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const uid = req.authUser!.userId;
  const n = db.notifications.find((item) => item.id === req.params.id);
  if (n && !n.readByUserIds.includes(uid)) {
    n.readByUserIds.push(uid);
    saveDatabase();
  }
  res.json({ ok: true });
});

// ============================================================================
// 13. DIGITAL STUDENT ID & DOCUMENT VAULT
// ============================================================================

app.get('/api/documents', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;
  if (user.role === 'student') {
    const stu = db.students.find((s) => s.userId === user.id);
    return res.json(stu ? db.studentDocuments.filter((d) => d.studentId === stu.id) : []);
  }
  if (user.role === 'admin') {
    return res.json(db.studentDocuments);
  }
  res.status(403).json({ error: 'Only the student owner or authorized administrator may access personal vault documents.' });
});

app.post(
  '/api/documents',
  authGuard,
  requireRole('student'),
  upload.single('file'),
  (req: AuthenticatedRequest, res) => {
    const schema = z.object({
      title: z.string().min(2).max(140),
      category: z.enum(['Marksheet', 'Certificate', 'Identity', 'Transcript', 'Other']),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success || !req.file) {
      return res.status(400).json({ error: 'Document title, category, and file are required.' });
    }

    const db = getDb();
    const stu = db.students.find((s) => s.userId === req.authUser!.userId);
    if (!stu) return res.status(404).json({ error: 'Student profile not found.' });

    const docItem = {
      id: `doc-${crypto.randomUUID().slice(0, 6)}`,
      studentId: stu.id,
      title: parsed.data.title.trim(),
      category: parsed.data.category,
      fileName: req.file.originalname,
      fileUrl: `/api/files/${req.file.filename}`,
      fileSizeKb: Math.max(1, Math.round(req.file.size / 1024)),
      uploadedAt: new Date().toISOString(),
      verified: false,
    };
    db.studentDocuments.unshift(docItem);
    saveDatabase();
    res.status(201).json(docItem);
  }
);

app.delete('/api/documents/:id', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const idx = db.studentDocuments.findIndex((d) => d.id === req.params.id);
  if (idx === -1) return res.status(404).json({ error: 'Document not found.' });

  const doc = db.studentDocuments[idx];
  const user = getUserById(req.authUser!.userId)!;
  const stu = db.students.find((s) => s.userId === user.id);

  if (user.role !== 'admin' && (!stu || doc.studentId !== stu.id)) {
    return res.status(403).json({ error: 'Not authorized to delete this document.' });
  }
  db.studentDocuments.splice(idx, 1);
  saveDatabase();
  res.json({ ok: true });
});

app.get('/api/verify-id/:studentCode', authGuard, (req, res) => {
  const db = getDb();
  const student = db.students.find(
    (s) => s.studentCode.toLowerCase() === String(req.params.studentCode).toLowerCase()
  );
  if (!student) return res.status(404).json({ error: 'Student ID not found in registry.' });
  const dept = db.departments.find((d) => d.id === student.departmentId);
  const course = db.courses.find((c) => c.id === student.courseId);
  res.json({
    verified: student.active,
    studentCode: student.studentCode,
    name: student.name,
    department: dept?.name || student.departmentId,
    course: course?.code || student.courseId,
    semester: student.semester,
    batch: student.batch,
    active: student.active,
  });
});

// ============================================================================
// 14. AI ASSISTANT, NOTES SUMMARIZER, QUIZ GENERATOR & PERFORMANCE ANALYZER
// ============================================================================

app.get('/api/ai/conversations', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const uid = req.authUser!.userId;
  const convs = db.conversations.filter((c) => c.userId === uid);
  const convIds = new Set(convs.map((c) => c.id));
  const msgs = db.messages.filter((m) => convIds.has(m.conversationId));
  res.json({ conversations: convs, messages: msgs });
});

app.post('/api/ai/conversations', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const nowIso = new Date().toISOString();
  const conv = {
    id: `conv-${crypto.randomUUID().slice(0, 8)}`,
    userId: req.authUser!.userId,
    title: String(req.body.title || 'New Academic Session').slice(0, 80),
    createdAt: nowIso,
    updatedAt: nowIso,
  };
  db.conversations.unshift(conv);
  saveDatabase();
  res.status(201).json(conv);
});

app.delete('/api/ai/conversations/:id', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const conv = db.conversations.find((c) => c.id === req.params.id && c.userId === req.authUser!.userId);
  if (!conv) return res.status(404).json({ error: 'Conversation not found.' });
  db.conversations = db.conversations.filter((c) => c.id !== conv.id);
  db.messages = db.messages.filter((m) => m.conversationId !== conv.id);
  saveDatabase();
  res.json({ ok: true });
});

app.post('/api/ai/chat', authGuard, async (req: AuthenticatedRequest, res) => {
  const schema = z.object({
    conversationId: z.string().min(1),
    message: z.string().min(1).max(4000),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: 'Please enter a valid question.' });

  const db = getDb();
  const uid = req.authUser!.userId;
  const user = getUserById(uid)!;

  let conv = db.conversations.find((c) => c.id === parsed.data.conversationId && c.userId === uid);
  if (!conv) {
    conv = {
      id: parsed.data.conversationId,
      userId: uid,
      title: parsed.data.message.slice(0, 48),
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    db.conversations.unshift(conv);
  } else if (conv.title === 'New Academic Session') {
    conv.title = parsed.data.message.slice(0, 48);
  }

  const history = db.messages
    .filter((m) => m.conversationId === conv!.id)
    .map((m) => ({ role: m.role, content: m.content }));

  let studentContext: string | undefined;
  if (user.role === 'student') {
    const stu = db.students.find((s) => s.userId === uid);
    if (stu) studentContext = buildStudentAIContext(stu);
  }

  try {
    const reply = await chatAcademicAssistant({
      message: parsed.data.message,
      history,
      studentContext,
      userRole: user.role,
    });

    const userMsg = {
      id: `msg-${crypto.randomUUID().slice(0, 8)}`,
      conversationId: conv.id,
      role: 'user' as const,
      content: parsed.data.message,
      createdAt: new Date().toISOString(),
    };
    const assistantMsg = {
      id: `msg-${crypto.randomUUID().slice(0, 8)}`,
      conversationId: conv.id,
      role: 'assistant' as const,
      content: reply,
      createdAt: new Date().toISOString(),
    };

    db.messages.push(userMsg, assistantMsg);
    conv.updatedAt = assistantMsg.createdAt;
    saveDatabase();

    res.json({ userMsg, assistantMsg, conversation: conv });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Gemini AI service request failed.';
    res.status(502).json({ error: msg });
  }
});

app.get('/api/ai/study-tools', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const uid = req.authUser!.userId;
  res.json({
    summaries: db.aiSummaries.filter((s) => s.userId === uid),
    quizzes: db.aiQuizzes.filter((q) => q.userId === uid),
  });
});

app.post(
  '/api/ai/summarize',
  authGuard,
  uploadMemory.single('file'),
  async (req: AuthenticatedRequest, res) => {
    if (!req.file) {
      return res.status(400).json({ error: 'Please upload a PDF or text study document (max 10MB).' });
    }
    const db = getDb();
    const subject = db.subjects.find((s) => s.id === req.body.subjectId);
    const subjectName = subject ? `${subject.code} ${subject.name}` : 'General Academic Subject';
    const mode = (['short', 'detailed', 'points', 'questions'].includes(req.body.mode)
      ? req.body.mode
      : 'detailed') as 'short' | 'detailed' | 'points' | 'questions';

    try {
      const result = await summarizeStudyDocument({
        fileBuffer: req.file.buffer,
        mimeType: req.file.mimetype || 'application/pdf',
        fileName: req.file.originalname,
        subjectName,
      });

      const saved = {
        id: `sum-${crypto.randomUUID().slice(0, 8)}`,
        userId: req.authUser!.userId,
        subjectId: req.body.subjectId || 'general',
        fileName: req.file.originalname,
        mode,
        ...result,
        createdAt: new Date().toISOString(),
      };
      db.aiSummaries.unshift(saved);
      saveDatabase();
      res.status(201).json(saved);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to summarize document.';
      res.status(502).json({ error: msg });
    }
  }
);

app.post(
  '/api/ai/quiz',
  authGuard,
  uploadMemory.single('file'),
  async (req: AuthenticatedRequest, res) => {
    if (!req.file) {
      return res.status(400).json({ error: 'Please upload a PDF or text study document (max 10MB).' });
    }
    const db = getDb();
    const subject = db.subjects.find((s) => s.id === req.body.subjectId);
    const subjectName = subject ? `${subject.code} ${subject.name}` : 'General Academic Subject';
    const questionCount = Number(req.body.questionCount) || 5;
    const questionMix = (['mcq', 'true_false', 'short_answer', 'mixed'].includes(req.body.questionMix)
      ? req.body.questionMix
      : 'mixed') as 'mcq' | 'true_false' | 'short_answer' | 'mixed';

    try {
      const generated = await generateQuizFromDocument({
        fileBuffer: req.file.buffer,
        mimeType: req.file.mimetype || 'application/pdf',
        fileName: req.file.originalname,
        subjectName,
        questionCount,
        questionMix,
      });

      const saved = {
        id: `quiz-${crypto.randomUUID().slice(0, 8)}`,
        userId: req.authUser!.userId,
        subjectId: req.body.subjectId || 'general',
        fileName: req.file.originalname,
        title: generated.title,
        questions: generated.questions,
        totalQuestions: generated.questions.length,
        createdAt: new Date().toISOString(),
      };
      db.aiQuizzes.unshift(saved);
      saveDatabase();
      res.status(201).json(saved);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to generate quiz.';
      res.status(502).json({ error: msg });
    }
  }
);

app.patch('/api/ai/quizzes/:id/score', authGuard, (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const quiz = db.aiQuizzes.find((q) => q.id === req.params.id && q.userId === req.authUser!.userId);
  if (!quiz) return res.status(404).json({ error: 'Quiz not found.' });
  quiz.lastScore = Number(req.body.score) || 0;
  saveDatabase();
  res.json(quiz);
});

app.post('/api/ai/analyze-performance', authGuard, async (req: AuthenticatedRequest, res) => {
  const db = getDb();
  const user = getUserById(req.authUser!.userId)!;

  let student =
    user.role === 'student'
      ? db.students.find((s) => s.userId === user.id)
      : db.students.find((s) => s.id === req.body.studentId);

  if (!student && user.role !== 'student') {
    student = db.students[0];
  }
  if (!student) return res.status(404).json({ error: 'Student profile not found.' });

  const attSummary = computeStudentAttendanceSummary(student.id);
  const { semesterSummaries, cgpa } = computeStudentSGPAAndCGPA(student.id);
  const subjects = db.subjects.filter(
    (s) => s.departmentId === student!.departmentId && s.semester === student!.semester
  );

  const subjectBreakdown = subjects.map((subj) => {
    const att = attSummary.subjectBreakdown.find((a) => a.subjectId === subj.id);
    const resItem = db.results.find(
      (r) => r.studentId === student!.id && r.subjectId === subj.id && r.published
    );
    const subjAssigns = db.assignments.filter((a) => a.subjectId === subj.id);
    const completed = subjAssigns.filter((a) =>
      db.submissions.some((sub) => sub.assignmentId === a.id && sub.studentId === student!.id)
    ).length;

    return {
      subjectCode: subj.code,
      subjectName: subj.name,
      attendancePct: att?.percentage ?? 0,
      latestMarksPct: resItem ? resItem.percentage : null,
      assignmentsCompleted: completed,
      assignmentsTotal: subjAssigns.length,
    };
  });

  try {
    const analysis = await analyzeAcademicPerformanceWithAI({
      studentName: student.name,
      semester: student.semester,
      cgpa,
      overallAttendance: attSummary.overallPercentage,
      subjectBreakdown,
      semesterTrend: semesterSummaries.map((s) => ({ semester: s.semester, sgpa: s.sgpa })),
    });
    res.json({
      studentName: student.name,
      studentCode: student.studentCode,
      cgpa,
      overallAttendance: attSummary.overallPercentage,
      subjectBreakdown,
      semesterTrend: semesterSummaries,
      analysis,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'AI performance analysis failed.';
    res.status(502).json({ error: msg });
  }
});

// ============================================================================
// 15. ADMIN AUDIT LOGS & EXPORTABLE REPORTS
// ============================================================================

app.get('/api/admin/audit-logs', authGuard, requireRole('admin'), (_req, res) => {
  res.json(getDb().auditLogs);
});

app.get('/api/admin/export/:type', authGuard, requireRole('admin'), (req, res) => {
  const db = getDb();
  const type = req.params.type;
  let csv = '';

  const escapeCsv = (val: unknown) => {
    const s = String(val ?? '');
    return `"${s.replace(/"/g, '""')}"`;
  };

  if (type === 'students') {
    csv = [
      'StudentCode,Name,Email,Department,Semester,RollNumber,Active',
      ...db.students.map((s) =>
        [s.studentCode, s.name, s.email, s.departmentId, s.semester, s.rollNumber, s.active]
          .map(escapeCsv)
          .join(',')
      ),
    ].join('\n');
  } else if (type === 'attendance') {
    csv = [
      'Date,StudentId,SubjectId,Slot,Status,MarkedVia',
      ...db.attendance.map((a) =>
        [a.date, a.studentId, a.subjectId, a.sessionSlot, a.status, a.markedVia]
          .map(escapeCsv)
          .join(',')
      ),
    ].join('\n');
  } else if (type === 'results') {
    csv = [
      'StudentId,SubjectId,Semester,MarksObtained,MaxMarks,Percentage,Grade,Status',
      ...db.results.map((r) =>
        [r.studentId, r.subjectId, r.semester, r.marksObtained, r.maxMarks, r.percentage, r.grade, r.status]
          .map(escapeCsv)
          .join(',')
      ),
    ].join('\n');
  } else {
    return res.status(400).json({ error: 'Unknown report type.' });
  }

  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="student_first_${type}_report.csv"`);
  res.send(csv);
});

// ============================================================================
// 16. SECURE FILE DOWNLOAD (WITH PATH TRAVERSAL CONFINEMENT)
// ============================================================================

app.get('/api/files/:filename', (req, res) => {
  const filename = path.basename(req.params.filename);
  const resolved = path.resolve(UPLOADS_DIR, filename);
  if (!resolved.startsWith(UPLOADS_DIR + path.sep) || !fs.existsSync(resolved)) {
    return res.status(404).json({ error: 'File not found.' });
  }
  res.sendFile(resolved);
});

// Multer & Express error handler
app.use((err: Error, _req: express.Request, res: express.Response, _next: express.NextFunction) => {
  res.status(400).json({ error: err.message || 'Request failed.' });
});

// ============================================================================
// 17. VITE DEV MIDDLEWARE / PRODUCTION STATIC SERVER (PORT 3000)
// ============================================================================

async function startServer() {
  const PORT = 3000;
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.resolve(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`STUDENT FIRST server running at http://0.0.0.0:${PORT}`);
  });
}

startServer();
